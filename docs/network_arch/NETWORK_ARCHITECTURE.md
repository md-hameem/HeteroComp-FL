# HeteroComp-FL — Network Architecture, Minimum Testbed, and Final Engineering Plan

**Status:** Final plan (uncommitted)  
**Date:** 16 Dec 2026  
**Evidence baseline:** `main` at `2dec8be`, reconciled with `docs/meeting_dec16/dec16_team_sync.md`  
**Companion figures:** `fig_min_testbed_network.png`, `fig_min_testbed_dataflow.png`, `fig_esp_software_stack.png`, `fig_hetero10_testbed.png` (deferred target)

> **What changed from the previous draft.** The earlier document described a two-Raspberry-Pi physical FL testbed with a Flower server, mandatory INA219 metering, and a 10-client hardware set. Verification against the Dec 16 deck and the code at `2dec8be` showed that:
> 1. The deck's only physical-evidence gate (F10) is **controller + training profiling on one real device**, not a two-client distributed FL loop or a 10-node rack.
> 2. The codebase has **no distributed Flower runtime**, the deck plans to **drop Flower claims**, and `fl/client.py` is a telemetry stub.
> 3. `profile_sbc.py` still profiles the **legacy** controller, while the deck requires `UnifiedRDController`.
> 4. Measured energy is **not a current paper claim**; the deck reframed the energy claim to simulated TX energy. Mandatory INA219/PPK2 hardware was over-scoped.
> 5. `tc netem` cannot run on an ESP32-S3. Network shaping for ESP clients must happen at the laptop/server-side or not be claimed.
> 6. The deck's device for F10 is **Pi Zero 2 W**. Choosing ESP32-S3 as the primary hardware requires a C port and a corresponding update to the deck/paper device wording.
>
> This document is the corrected, resource-minimal, **ESP32-S3-first** final plan.

---

## Table of Contents

| # | Section | What it answers |
| --: | :--- | :--- |
| 0 | [Executive decision](#0-executive-decision) | What to buy, what not to buy, and the order of work |
| 1 | [Verified baseline and corrections](#1-verified-baseline-and-corrections) | What is actually in the repo and deck at `2dec8be` |
| 2 | [Claim-to-evidence map](#2-claim-to-evidence-map) | Which claims need simulation, which need hardware |
| 3 | [Final network architecture](#3-final-network-architecture) | ESP-first minimal topology, addressing, protocol, emulation limits |
| 4 | [Per-round data flow](#4-per-round-data-flow) | Two ESP client lanes, wire payload, server aggregation, telemetry |
| 5 | [Minimum hardware and BOM](#5-minimum-hardware-and-bom) | 1-board F10 set, optional second board, Pi comparison, costs |
| 6 | [Engineering plan before physical realization](#6-engineering-plan-before-physical-realization) | D3.1 fixes, wire format, C core, model training for ESP and Pi |
| 7 | [Phased execution](#7-phased-execution) | Exact gates from current code to hardware evidence |
| 8 | [Deferred heterogeneous 10-client target](#8-deferred-heterogeneous-10-client-target) | What the 10-node diagram is and why not to buy it now |
| 9 | [Measurement and logging protocol](#9-measurement-and-logging-protocol) | What to measure, repeat count, censoring, `sim_*`/`host_*` |
| 10 | [Risks and mitigations](#10-risks-and-mitigations) | The real failure modes in an ESP-first plan |
| 11 | [File map and reproducibility](#11-file-map-and-reproducibility) | Files, regeneration, checks |
| A | [Appendix A — Models and memory](#appendix-a--models-and-memory) | Verified parameter counts, budgets, storage feasibility |
| B | [Appendix B — Glossary](#appendix-b--glossary) | Terms |
| C | [Appendix C — Repository anchors](#appendix-c--repository-anchors) | Code and report locations |

---

## 0. Executive decision

**Decision: ESP32-S3-first, simulation-first, one board before two, zero boards before the software gates pass.**

| Question | Final answer |
| :--- | :--- |
| What is the minimum hardware to buy now? | **Nothing yet.** Complete Section 6 gates first. |
| What is the minimum physical set for the paper? | **1× ESP32-S3-DevKitC-1 N8R8** for F10-equivalent profiling (UnifiedRD controller + EdgeMLP training latency and memory). |
| When add a second board? | Only for a 2-client transport/aggregation sanity check, after the host C core and golden vectors pass. **2× ESP32-S3** total. |
| What about Raspberry Pi Zero 2 W? | **Borrow one** if already available as a Python parity reference; do not buy one for the minimum plan. If used for F10, report it as Pi measurements. |
| What about Flower? | **Do not use it.** The deck drops unused Flower claims; the physical protocol is a small native TCP binary server on the existing laptop. |
| What about INA219/PPK2? | **Not required.** Current paper claims use simulated TX energy; add power meters only if a separate measured-energy claim is added. |
| What about 10 clients / Jetson / switch / SDR? | **Do not buy.** Deferred future-work target; see Section 8. |
| What about network emulation on ESP? | **Not on the client.** ESP32-S3 has no Linux `tc`. Either shape at the laptop/server side in a documented experiment or report observed Wi-Fi timing only. |
| What must change in the deck? | Slide 9/10 say Pi Zero 2 W for F10. Change the device wording to **ESP32-S3 C profiler** if no Pi measurement is made. |

**Indicative hardware spend for the minimum plan:** one ESP32-S3-DevKitC-1 N8R8 plus a USB-C data cable/5 V supply is roughly **US$10–25**; a second identical board brings the set to roughly **US$20–50**. These are rough purchase ranges, not quotes, and exclude the existing laptop and Wi-Fi AP.

---

## 1. Verified baseline and corrections

### 1.1 Repository and deck checks at `2dec8be`

| Check | Result | Evidence |
| :--- | :--- | :--- |
| Test suite | **42 passed** | `.venv/bin/python -m pytest -q` |
| Lint | **clean** | `.venv/bin/ruff check src tests scripts` |
| Types | **clean, 31 files** | `.venv/bin/mypy src` |
| Active FL loop | In-process native PyTorch; **not distributed** | `src/heterocomp/fl/runner.py` |
| Flower usage | `flwr==1.45.0` declared; no runtime use in `runner.py`; `fl/client.py` is a 29-line telemetry stub | `fl/client.py`, `fl/server.py`, `README.md` |
| Physical profiler | `scripts/profile_sbc.py` imports legacy `JointCompressionController` | `scripts/profile_sbc.py:24,34` |
| Current compression config | `compression.bit_set: [2, 4, 8]`; `compression.unified.sparse_bits: [1, 2, 4, 8]` | `configs/base.yaml` |
| Deck-locked menu | `{sp_1b, sp_2b, sp_4b}`; `sp_8b` drop is **not yet landed** | Deck Slides 4, 7, 9, 10; `AUDIT.md` C3/M4 |
| ESP32 client code | **None** in `src/` or `scripts/`; ESP exists only as simulation config | `configs/base.yaml`, `systems/hardware.py` |
| Wire payload serializer | **No full encode/decode of values + scales + header**; only Golomb-Rice index codec exists | `compression/wire_bits.py` |
| Local raw datasets | Absent (`data/` contains only README and `.gitkeep`) | `data/` |
| Model parameter counts | UCI-HAR CNN **22,302**; WISDM CNN **24,534**; Edge-IIoT MLP **15,247** | computed from `models/` |
| Indicative PyTorch process RSS | Legacy profiler on this x86 host reported **535.0 MB RSS** | `scripts/profile_sbc.py --dim 1000 --iters 3` (host measurement, not Pi) |

### 1.2 Corrections to the earlier draft

| Earlier statement | Corrected statement |
| :--- | :--- |
| "2× Pi Zero 2 W is the minimum physical testbed." | That is the minimum for a **two-client physical FL loop**, which is not the deck's F10 gate. The minimum for the current paper is **one device profiler**; adding the second board is a sanity check. |
| "Laptop runs Flower server on gRPC `:8080`." | The repo has no Flower runtime and the deck drops Flower claims. Use a **native TCP binary server**; if Flower is ever integrated, it is a separate future change. |
| "INA219 is mandatory on each Pi." | **Not mandatory.** Simulated TX energy is the claim. Power meters are optional and only for a measured-energy claim. |
| "`tc netem` shapes each client's egress." | `tc` requires Linux; it cannot run on ESP32-S3. Use laptop/server-side shaping, or report observed Wi-Fi timing without claiming emulated rate/deadline control. |
| "Wire codec is complete." | Index coding exists; **full payload serialization is missing**, and the 2-bit Dual-Init arm has a scale-field gap (Section 6.2.3). Freeze the format before any C port. |
| "The network diagram shows the current architecture." | It shows the **proposed target**. It must not imply existing Flower/gRPC or existing two-client runtime. The figures are now labelled accordingly. |

### 1.3 What the deck actually commits to

From `docs/meeting_dec16/dec16_team_sync.md` (Slides 7–10):

1. **D3.1 unification:** promote `UnifiedRDController` to canonical `heterocomp`, one `Budget` object, drop legacy duplicate branch and unused `flwr` claims, lock `sparse_bits: [1, 2, 4]`.
2. **Protocol:** pre-register `200`-round horizon, Gaussian/log-normal CSI error ($\sigma \in \{10\%, 20\%\}$) across backoff $\beta \in \{1.0, 0.90, 0.85\}$, and re-anchor targets.
3. **D3.2 is conditional:** add per-tensor Top-$k$ only if UCI-HAR Track B still shows convolution-layer starvation after D3.1.
4. **5-seed simulation campaign:** seeds $\{13, 29, 47, 71, 101\}$, 3 datasets, Track A + Track B, ablations, dropout stress, Pareto curves with CIs. This is the paper's main evidence and needs **no physical clients**.
5. **F10 physical evidence:** benchmark unified controller + training latency (ms) and peak RSS (MB) on a real Pi Zero 2 W. Slide 10 assigns this to Track 1.

The deck does **not** require a distributed two-client FL loop, a 10-node testbed, measured energy, real radio, or Jetson hardware. Those were proposed add-ons in the earlier document.

---

## 2. Claim-to-evidence map

| Claim | Evidence needed | Where it is produced | Hardware needed |
| :--- | :--- | :--- | :--- |
| Compressed updates beat baselines on bytes/accuracy | 5-seed simulation Pareto curves, `bytes_to_target`, CIs | In-process runner on Kaggle/CPU | **None** |
| Method works under Gaussian CSI error and fading deadlines | 200-round pre-registered simulation | Runner, D3.1 | **None** |
| Controller is feasible on target hardware | p50/p95 controller ms, peak memory/RSS | Updated profiler on real device | **1× ESP32-S3** (ESP-first) or 1× Pi Zero 2 W |
| On-device local training is feasible for target model | Per-step forward/backward + SGD latency, memory high-water mark | C profiler on real device | **1× ESP32-S3** after C training port |
| Two-client upload/aggregate/broadcast works end to end | One round completes with correct wire decode and aggregation | Laptop server + 2 clients | **2× ESP32-S3** (optional sanity check) |
| Heterogeneous 3-tier behavior | Per-tier latency/energy/no-update | 10-node physical set or simulation | **Deferred**; requires full C/TFLite Micro client |
| Real radio/NB-IoT behavior | RF traces or SDR measurements | None in current plan | **Deferred / separate paper** |
| Measured energy | Power meter traces per client-round | INA219/PPK2 | **Not a current claim** |

**Rule:** never use ESP measurements to support a sentence that says "measured on Raspberry Pi Zero 2 W", and never present simulated Tier 1 numbers as ESP hardware measurements.

---

## 3. Final network architecture

### 3.1 Topology

![Minimum resource testbed network](fig_min_testbed_network.png)

**Minimum physical topology (ESP32-S3-first):**

- **Client #1:** ESP32-S3-DevKitC-1 N8R8 at `192.168.50.31`, C firmware, USB 5 V power, 2.4 GHz Wi-Fi. This one board is sufficient for F10-equivalent profiling.
- **Client #2 (optional):** identical board at `192.168.50.32`, dashed/secondary. Add only for two-client transport sanity.
- **Access point:** the existing Wi-Fi router/AP at `192.168.50.1`, isolated from the internet, **2.4 GHz** band (ESP32-S3 is 2.4 GHz only).
- **Server:** existing x86_64 laptop at `192.168.50.10`, running the native Python aggregation server, validation, and telemetry logger over a small binary TCP protocol (proposed port `9000/tcp`).
- **Optional Pi:** one borrowed Raspberry Pi Zero 2 W on the same LAN, used only as a Python parity reference. Not purchased for the minimum plan.
- **Not present:** managed switch, USB-Ethernet adapters, INA219/PPK2, Jetson, 10-node rack, SDR.

### 3.2 Addressing and ports

| Device | Address | Protocol / role |
| :--- | :--- | :--- |
| Laptop server | `192.168.50.10/24` | TCP `9000` binary protocol; SSH for admin/logs |
| AP / router | `192.168.50.1/24` | Isolated LAN, no WAN route, 2.4 GHz for ESP32-S3 |
| ESP32-S3 #1 | `192.168.50.31/24` | Tier 1 C client; controller/training profiles |
| ESP32-S3 #2 (optional) | `192.168.50.32/24` | Tier 1 C client for two-client sanity |
| Optional Pi | `192.168.50.21/24` | Python parity reference, if borrowed |
| Optional microSD on ESP | local storage | Only if full Edge-IIoT shard training is attempted |

### 3.3 Protocol requirement (no Flower)

The deck drops unused Flower claims, and Flower gRPC/protobuf is too heavy for an ESP32-S3 client. The physical testbed protocol is therefore a small native binary protocol over TCP:

- fixed-size header (384 bits reserved by current wire accounting), version, round, client ID, sample count, flags, arm, `k`, `b`, `wire_bits`, scale/metadata, branch-specific index payload (Golomb-Rice bitstream or bitmask), quantized value codes, optional guard scale;
- server decodes with a Python decoder that is tested round-trip against the C encoder;
- server replies with the aggregated global model as flat float32 parameter bytes in a frozen layout;
- all messages are length-prefixed and versioned; `no_update` is an explicit message with a reason code, not silence.

**Before the protocol can exist:** implement the missing full wire serializer/decoder (Section 6.2.3) and the server loop. The existing `fl/server.py` aggregation function is reusable; transport is new.

### 3.4 Network emulation boundary

`tc netem` is a Linux queuing discipline. It cannot run on an ESP32-S3. For the minimum plan:

- **Do not claim** 100 kbps / 1.5 s emulated radio on ESP by running `tc` on the client.
- **For controller/training profiling (F10):** network emulation is unnecessary. The profiler runs locally on the board; only compute time and memory are measured (`host_*`). Channel and deadline performance stay in simulation (`sim_*`).
- **For the optional two-client FL sanity:** measure actual Wi-Fi upload/ack wall-clock time and label it as observed LAN/Wi-Fi timing, not as emulated `100kbps_tight`.
- **If a shaped physical network is later required:** put a Linux gateway between clients and server (laptop-hosted AP or router with `tc` on a dedicated interface) and shape there. This adds hardware/config and is outside the minimum plan.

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
| 1 | ESP32-S3 | Read the client-local shard from flash/PSRAM (or optional microSD). | Feature batch; never leaves the board |
| 2 | ESP32-S3 | Local training: $S=15$ SGD steps, momentum $0.9$, weight decay $5\times10^{-4}$, batch 32. | Local update $g_i^t$, training wall-clock `host_train_step_ms` |
| 3 | ESP32-S3 | Add residual and clip: $r_i^t=\mathrm{clip}_{99.9}(g_i^t+e_i^{t-1})$. | Residual-augmented vector |
| 4 | ESP32-S3 | C `UnifiedRDController` selects arm from $\{1b,2b,4b\}$ minimizing distortion + rate cost under $B_{\max}$ with $\delta_{\min}=0.05$. | $(k_i^t,b_i^t)$, arm, `wire_bits <= B_max`, controller time |
| 5 | ESP32-S3 | Quantize, pack Golomb-Rice indices or bitmask, optional $\alpha$ guard; send binary payload over Wi-Fi TCP. | `payload_i`; local EF residual updated; `no_update` with reason if infeasible |
| 6 | Laptop | Decode each payload with matching Python codec; verify `wire_bits` and header. | Decoded update vectors; active set |
| 7 | Laptop | Aggregate active updates with sample-count weights and global norm clip; broadcast $w_{t+1}$ to both clients. | Next global model; active set; per-client bytes |
| 8 | Laptop | Validation + telemetry logging. | Accuracy / macro-F1, `bytes_to_target`, `not_reached`, `sim_*` and `host_*` |

Core equations (unchanged from Spec v3.0):

$$
g_i^t = \nabla F_i(w_t)
$$

$$
r_i^t = \mathrm{clip}_{99.9}\left(g_i^t + e_i^{t-1}\right)
$$

$$
(k_i^t,b_i^t) = \arg\min_{k,b} \; D_i(k,b) + \lambda \frac{R_i(k,b)}{32d}
\quad \text{s.t. } \mathrm{wire\_bits}_i^t \le B_{\max,i}^t
$$

$$
e_i^t = r_i^t - \hat{g}_i^t
$$

$$
w_{t+1} = \frac{\sum_{i \in \mathcal{A}_t} n_i \hat{g}_i^t}{\sum_{i \in \mathcal{A}_t} n_i}
$$

**Controller menu to implement (D3.1):** the deck locks `sparse_bits: [1, 2, 4]` (dropping `sp_8b`). The current `base.yaml` still contains `[1, 2, 4, 8]`; do not port the old menu into C.

**`no_update` path:** if the estimated channel/budget is infeasible, residual is zero, or the contraction check fails, the client emits a `no_update` payload (`385` bits by current accounting: 384-bit header + 1 bit) with a reason code (`energy_exceeded`, `deadline_exceeded`, `contraction_infeasible`, `zero_residual`). The residual decays by $0.9$ rather than draining silently, and the reason histogram is logged.

---

## 5. Minimum hardware and BOM

### 5.1 Final minimum BOM (ESP32-S3-first)

| Item | Qty | Minimum specification | Why |
| :--- | --: | :--- | :--- |
| ESP32-S3-DevKitC-1 N8R8 | **1** | 8 MB PSRAM, 512 KB SRAM, 2.4 GHz Wi-Fi, USB | F10-equivalent controller + EdgeMLP training profiler |
| USB-C data cable + 5 V supply | 1 | Data-capable, stable 5 V | Flashing and power |
| Existing x86_64 laptop | 1 (existing) | Linux, 8 GB+ RAM, Wi-Fi/LAN | Developer host, aggregation server, telemetry |
| Existing Wi-Fi AP | 1 (existing) | 2.4 GHz, isolated SSID, no WAN | ESP connectivity |
| **Second ESP32-S3 (optional)** | +1 | Identical board | Only for 2-client transport sanity after host C parity |
| Borrowed Pi Zero 2 W (optional) | at most 1 | 512 MB, microSD, 5 V PSU | Only if already available for Python parity/F10 |
| microSD breakout (optional) | at most 1 | SPI microSD + card | Only if full Edge-IIoT shard training on ESP is attempted |

**Not in the minimum BOM:** managed switch, USB-Ethernet adapters, INA219/PPK2, Jetson Orin Nano, 10-node set, SDR, extra power banks.

**Indicative spend:** one board + cable ≈ US$10–25; two boards ≈ US$20–50. Verify local availability and prices; hardware estimates are not research results.

### 5.2 Why ESP32-S3-first, honestly

The user's real-world constraint is availability and cost, and ESP32-S3 is the paper's Tier 1 device (60% of the simulated mixture). It is the right **primary** device under that constraint. But the engineering cost is real and must be stated:

| Criterion | Pi Zero 2 W | ESP32-S3 |
| :--- | :--- | :--- |
| Hardware cost / availability | Higher; availability can fluctuate | Lower, widely available; **preferred** |
| Runs current Python/PyTorch | Yes, with 512 MB memory risk | No |
| Needs C port before any hardware evidence | No controller port; update profiler script | **Yes: controller + training + wire codec** |
| Time to first host-tested profiler | Hours after D3.1 | Days–weeks (host C + golden tests) |
| Directly matches deck F10 wording | **Yes** (deck says Pi Zero 2 W) | No — requires deck/paper device change |
| Matches Tier 1 claim (60% of paper design) | No (Tier 2) | **Yes** |
| Memory constraint | 512 MB total; PyTorch process risk (indicative 535 MB on x86 host) | 512 KB SRAM + 8 MB PSRAM; must design workspace carefully |
| Dataset storage | microSD/Linux filesystem | UCI-HAR shard fits; Edge-IIoT full shard (~35 MB/client float32) generally does not fit 8 MB |

**Final policy:** ESP32-S3 is the primary physical device. If a Pi Zero 2 W is already available at zero cost, run the updated Python profiler too and report Pi results separately; it is useful cross-validation and avoids changing the deck wording. Do not buy a Pi if none is available; instead update the deck F10 wording to ESP32-S3.

### 5.3 Walk-away rule

Do not order even one board until Section 6's Python unification, wire serializer, C core host build, and golden-vector tests pass. A board that cannot talk to a verified protocol produces only anecdotal numbers and ties up the same limited engineering time the paper needs for D3.1 and the 5-seed campaign.

---

## 6. Engineering plan before physical realization

![Pre-hardware engineering gates](fig_esp_software_stack.png)

This is the core of the final plan. Physical realization is the **last** step, not the first.

### 6.1 Gate 0 — Python unification (D3.1)

Files: `configs/base.yaml`, `src/heterocomp/fl/runner.py`, `src/heterocomp/compression/unified.py`, `src/heterocomp/compression/controller.py`, `scripts/profile_sbc.py`, `tests/`.

Required changes:

1. **Single pipeline:** make `UnifiedRDController` the canonical `heterocomp` implementation. Remove or archive `JointCompressionController` after byte-parity verification on the same inputs; `runner.py` method `heterocomp` must use the same controller as the bake-off path.
2. **Single `Budget` object:** remove the double-reserve (legacy `RESERVED_OVERHEAD_BITS` vs. controller-internal accounting) so `B_max` means the same thing across `heterocomp`, bake-off methods, and baselines (audit M1).
3. **Lock the menu:** set `compression.unified.sparse_bits: [1, 2, 4]` (and remove the legacy `bit_set: [2,4,8]` / `sp_8b` path from active config) in the same PR as the controller promotion; update validation tests. Do not leave `[1,2,4,8]` in `base.yaml` while claiming the menu is locked.
4. **Protocol preregistration:** implement Gaussian/log-normal CSI estimation error ($\sigma \in \{10\%, 20\%\}$) across backoff $\beta \in \{1.0, 0.90, 0.85\}$ for the 200-round horizon; current code only supports uniform error. Update `protocol_sha256` and re-anchor targets only as the deck pre-registers.
5. **Fix `profile_sbc.py`:** accept `--controller unified`, model/dataset options, warm-ups, at least 50 measured iterations, report median/p95, peak RSS, swap, torch thread count, and device identity. Never import the legacy controller.
6. **Drop unused Flower claims:** keep the native server path clear; only remove the `flwr` dependency when it is actually unused by code/scripts/tests (currently declared in `pyproject.toml`, `scripts/kaggle_setup.py`, and docs).
7. **Regression gate:** keep all tests passing, ruff clean, mypy clean; add tests for unified path, single budget parity, wire serializer, Gaussian noise, and profiler output schema.

### 6.2 Compression engineering

#### 6.2.1 Freeze the Python source of truth first

Before C, freeze the exact semantics from `UnifiedRDController` (menu `{1,2,4}`, ratio grid, `k_cap(b)` budget fallback, clipping percentile, $\delta_{\min}$, staleness decay, EF update, `no_update` reasons) and generate golden vectors. The C port must implement exactly this frozen behavior, not an independently redesigned compressor.

#### 6.2.2 C core API and workspace design

Proposed portable C11 module (kept in repo, built on host x86 first, then cross-compiled with ESP-IDF):

- `wire_bits_*`: exact bit-count functions (header 384, scale 32, optional guard 32, Golomb-Rice or bitmask crossover, $k \cdot b$ value bits, extra 32 bits for 2-bit dual-init where applicable).
- `heterocomp_controller_update(state, grad, residual, d, budget_bits, params, output, workspace)`: returns arm, $k$, $b$, `wire_bits`, scale/metadata, quantized update, next residual, reason code.
- `heterocomp_encode_payload(...)` / `heterocomp_decode_payload(...)`: exact binary packet; Python decoder mirrors it.
- All hot-path buffers preallocated; no `malloc` inside a round.
- Float32 compute; integer32/uint32 for indices and bit counts; deterministic reduction order; compile with `-fno-fast-math -ffp-contract=off` (or equivalent).
- Index width: model dimensions are below 65,536 (max verified 24,534), so `uint16_t` indices are sufficient; this reduces workspace versus 32-bit indices.
- Memory estimate at $d=24{,}534$: gradient/residual/scratch float arrays are roughly 100 KB each; a naive full workspace is several hundred KB and can exceed the 512 KB SRAM. Use PSRAM for large arrays and in-place updates where possible; measure actual high-water mark on the board.

#### 6.2.3 Wire serializer gap to fix before the C port

The repo currently has only `golomb_rice_encode_indices` / `decode_indices` and bit-count functions; there is **no complete payload encoder/decoder** for the actual model update. In addition, the 2-bit Dual-Init arm uses two centroids (`c1`, `c2`) while `CompressionResult.scale_a` exposes only one scale value; current bit accounting reserves base 32 + extra 32 scale bits for that arm. Before freezing the format:

1. Add explicit fields for all reconstruction metadata (for example `scale_b`/second centroid for 2-bit Dual-Init, or a documented packed representation for both centroids).
2. Define the exact 384-bit header layout: version, arm, $k$, $b$, flags (index mode, guard), bit counts, reserved bits.
3. Define value code mapping for $b=1$ (sign + scale), $b=2$ (two centroids with signs), $b=4$ (mid-tread integer codes with `clip_a`), and optional $\alpha$ guard.
4. Implement Python `encode_payload` / `decode_payload` with round-trip tests: decoded codes reconstruct the dequantized vector; `wire_bits` equals the byte length × 8 (accounting for padding rules).
5. Freeze the format with a version tag; C encoder and Python server decoder must share it.

#### 6.2.4 Golden-vector parity tests

Generate a small fixed suite (not raw datasets):

- several $d$ values including 15,247, 22,302, 24,534;
- budgets covering dense fit, sparse fit, deep fade, zero residual, infeasible budget;
- outputs: `valid_update`, `arm_name`, `k`, `b`, `wire_bits`, scale(s), alpha guard flag/value, quantized vector (bit-exact codes; float tolerance for dequantized values), next residual, reason code;
- deterministic weight/gradient fixtures from the Python reference.

C host tests must pass all golden vectors before ESP-IDF cross-compilation. Add `no_update` and tie cases. If a floating-point near-tie flips an arm, either make tie-breaking deterministic and identical or record/document the tolerance; do not hide mismatches.

### 6.3 Model training engineering

#### 6.3.1 Models and layout

Verified parameter counts:

| Dataset | Model | Parameters | C training priority |
| :--- | :--- | --: | :--- |
| Edge-IIoTset | MLP 46 → 128 → 64 → 15 | **15,247** | **First** — linear + ReLU + cross-entropy; simplest to port |
| UCI-HAR | 2-block 1D CNN, 1 channel, 6 classes | **22,302** | Second (requires Conv1d, GroupNorm, pooling backward) |
| WISDM-W | 2-block 1D CNN, 8 channels, 18 classes | **24,534** | Second/after UCI-HAR |

Freeze a **parameter layout manifest** generated from the Python model: ordered parameter names, shapes, and flat offsets. C uses that exact flat order for weights, momentum buffers, residual vectors, and gradients. Never infer layout independently in C.

#### 6.3.2 Training semantics to match

- Local copy of global model; $S=15$ SGD steps; batch 32; momentum $0.9$; weight decay $5\times10^{-4}$; dataset LR (UCI 0.05, WISDM 0.02, Edge 0.05 from current config).
- Sample batch indices must match between Python and C. Porting NumPy's PCG64/shuffle to C is unnecessary: precompute a small per-round batch-index schedule on the laptop/Python side from the run seed and client, and load it into the client (or use an explicitly documented C-friendly RNG for hardware smoke tests). Keep schedules with the run artifacts, not raw data.
- Preserve the exact sign convention of the local update (`delta = global_flat - local_flat`) and the server aggregation/update rule; a sign error produces plausible-looking but wrong FL training.
- Cross-architecture float32 results will not be bit-identical; compare loss/weights within tolerance and wire bits on identical exported float inputs. Acceptance criteria must be set before running hardware and reported honestly.

#### 6.3.3 ESP32-S3 training path

1. **Port EdgeMLP first.** Implement float32 forward (Linear + ReLU + softmax cross-entropy), backward, SGD+momentum+weight decay, and parameter flattening in C. This covers the Edge-IIoTset model and is the least risky real on-device training proof.
2. **Profile before full CNN.** Run:
   - controller-only profiling on real gradient vectors at $d \in \{22{,}302, 24{,}534\}$ (F10-equivalent);
   - EdgeMLP local-training profiling on real prepared batches (per-step and per-round latency, heap/PSRAM high-water, stack headroom, binary flash size).
3. **CNN training is a separate port.** Conv1d + GroupNorm + MaxPool + AdaptiveAvg/MaxPool backward for UCI-HAR/WISDM is substantially more code. Do not block the minimum plan on it. If time allows, add it after EdgeMLP passes; until then, do not claim measured CNN training on ESP.
4. **Use `host_*` log names only for measured ESP values.** Simulated channel/energy/deadline values remain `sim_*` and come from the runner, not from the board.

**Dataset storage reality check (important):**

| Dataset | Shard size indication | ESP32-S3 feasibility |
| :--- | :--- | :--- |
| UCI-HAR Track A | Roughly 7,209 train samples / 21 subjects ≈ 340 samples/client; 561 float32 features ≈ ~0.77 MB/client average (estimate; verify after data prep) | Fits 8 MB PSRAM/flash with careful layout; CNN training kernel is the harder part |
| WISDM-W Track A | 8 channels × 200 samples × float32 = 6.4 KB/window; total depends on windows/subject | Likely fits PSRAM for a client shard; verify window count and float32 size before claiming |
| Edge-IIoTset Track A | 1,885,728 unique rows / 10 blocks ≈ 188,573 rows/client; × 46 features × 4 bytes ≈ **34.7 MB/client** (arithmetic from `BAKEOFF_V1_REPORT`/data README counts) | **Does not fit** 8 MB PSRAM or typical 8 MB flash as float32; full-shard training needs microSD or a validated compact representation |

Do not silently replace the full shard with a tiny subset and call it the same experiment. If a prepared subset or SD-backed shard is used for profiling, label it as such; if full Edge-IIoT shard training is needed on ESP, include the optional microSD breakout + card and validate feature storage precision.

#### 6.3.4 Pi Zero 2 W path (if borrowed)

Pi needs time, not a C port:

1. Update `scripts/profile_sbc.py` to use `UnifiedRDController` and the same models/datasets; run a lightweight single-client profile without Flower.
2. Run EdgeMLP first; then UCI-HAR/WISDM CNN if memory permits. Set `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`, disable CUDA, avoid loading test/val splits, and log `psutil` peak RSS plus swap.
3. **Memory risk is real:** a local run of the legacy profiler on x86 reported **535 MB RSS**; the Pi Zero 2 W has 512 MB total. That x86 number is not a Pi measurement, but it shows why "PyTorch on a 512 MB board" cannot be assumed. Test on the actual board and report OOM/swap honestly. If it cannot fit, that is itself a valid finding; do not silently switch hardware and present it as Pi.
4. Do not install or claim Flower for this profiler; the profile covers local training + controller, matching F10's actual wording.

### 6.4 Server and logging implementation

- Extend the existing `fl/server.py` aggregation logic with a small length-prefixed TCP server (stdlib `socket`/`struct` or minimal dependency). It receives binary payloads, decodes them with the frozen Python codec, validates `wire_bits`, aggregates active updates with sample counts, and broadcasts flat weights.
- Log per-client and per-round JSONL with `sim_*` and `host_*` names separate. Include device identity, firmware Git commit, model layout hash, protocol hash, run seed/config hash.
- No changes to `configs/base.yaml` invariants without team sign-off; add ablation/test overrides only under `configs/ablations/`.

---

## 7. Phased execution

| Phase | Work | Gate to next phase | Hardware spend |
| --: | :--- | :--- | :--- |
| **P0** | D3.1 unification: single pipeline + `Budget`, menu `[1,2,4]`, Gaussian CSI, fix `profile_sbc.py`, wire serializer/decoder, tests | All tests + ruff + mypy clean; unified x86 profiler runs; wire round-trip passes | **$0** |
| **P1** | Portable C core on x86 + golden vectors + x86 profiler | Bit-exact wire bits/arms on golden vectors; host latency/heap logged | **$0** |
| **P2** | 5-seed simulation campaign (main paper evidence) per deck | Pre-registered protocol; Pareto curves/CIs; no Test access until locked | **$0 compute on Kaggle/CPU** |
| **P3** | ESP-IDF firmware on **1× ESP32-S3**: controller profiler, then EdgeMLP training profile | ≥3 repeats; p50/p95 controller/training ms + heap high-water; logs separate from `sim_*` | **~US$10–25** |
| **P4 (optional)** | Two-client binary FL sanity with **2× ESP32-S3** + laptop server | Round completes; decode matches C encoder; upload/ack observed timing logged | **+~US$10–25** |
| **P5** | Finalize 8-page manuscript; update deck F10 device wording if no Pi was measured | Claims match evidence; acceptance gates in Section 9 pass | **$0** |
| **Deferred** | 10-client heterogeneous set, Jetson, measured energy, SDR/real radio | Separate scope/funding and port work | Do not buy |

**Why this order:** D3.1 and P1 determine whether the C port is chasing a moving target. P2 is the paper's main evidence and must not depend on hardware availability. P3 is small and cheap once the host C core is verified. P4 is optional and must not delay submission.

---

## 8. Deferred heterogeneous 10-client target

![Deferred heterogeneous 10-client testbed](fig_hetero10_testbed.png)

The 10-client figure is retained only as a **future-work target**, not as a purchase list. It shows the deferred native-server target, with no Flower runtime, no mandatory power meters, and shaping (if ever needed) only on the laptop/gateway side.

- **Mixture:** 6× ESP32-S3 (60%) + 3× Pi Zero 2 W (30%) + 1× Jetson Orin Nano 8 GB (10%), matching `configs/base.yaml`.
- **Why 10:** smallest integer set that exactly realizes 60/30/10; gives all three tiers.
- **What it would require:** a complete C training + wire client for ESP32-S3 (or TFLite Micro client), Pi/Jetson Python clients, a native server, per-tier storage/power/cooling, and a reason to claim heterogeneity that simulation cannot provide.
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
| Simulated transmit time / energy / miss | Link/energy/deadline model in runner | `sim_tx_time_s`, `sim_energy_j`, `sim_deadline_miss` |
| Accuracy / macro-F1 | Validation metric; Test only after lock | Server validation |
| `bytes_to_target` | Cumulative wire bytes until target reached | Wire accounting |
| `not_reached` | Right-censored outcome at horizon | Evaluation |
| `no_update` rate | Fraction of client-rounds with no update; reason histogram | Client/server logs |
| Active set | Clients contributing valid updates per round | Server log |

### 9.2 Seeds, repeats, censoring

- Simulation seeds: `[13, 29, 47, 71, 101]` from `configs/base.yaml`.
- Hardware profiling: at least **3 independent repeats** per configuration; report all repeats and median/p95, not one lucky run.
- If a target is not reached by the horizon, record `not_reached`; do not impute a round, drop the seed, or relabel.
- A `no_update` is a valid outcome and must be counted with its reason code.
- Do not report `0.00%` simulated misses as robustness when a bounded CSI/noise construction makes zero misses tautological; test the Gaussian regime per D3.1.
- Keep configuration hashes (`protocol_sha256`, `run_config_sha256`) with every logged result.

### 9.3 Logging layout

```text
docs/network_arch/                    # committed diagrams + this document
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

---

## 10. Risks and mitigations

| Risk | Why it matters | Mitigation |
| :--- | :--- | :--- |
| **Deck/paper claims Pi Zero 2 W F10, plan uses ESP** | Reviewer or advisor sees mismatch between hardware and claimed device | Borrow a Pi if available, or update Slides 9–10/paper wording to "ESP32-S3 C client profiler" before submission |
| **C port consumes the schedule** | D3.1, 5-seed campaign, and writing are higher-value paper work | Gate: host C core + golden tests before buying; port EdgeMLP/controller first; CNN training optional |
| **Wire format incomplete / 2-bit scale gap** | Encoder in C and decoder in Python disagree; results invalid | Implement and freeze full serializer, fix second centroid field, round-trip and golden tests before firmware |
| **Floating-point parity drift** | Same algorithm produces different arms/loss on x86 vs ESP | Deterministic compile flags, fixed reduction order, golden vectors, documented tolerances/tie-breaking |
| **ESP memory/PSRAM bandwidth** | Naive workspace exceeds 512 KB SRAM; PSRAM slower than modeled compute | In-place buffers, `uint16` indices, preallocated workspace, measure heap/PSRAM high-water on board |
| **Pi Zero 2 W OOM/swap** | PyTorch process can exceed 512 MB | If used, test on real Pi with RSS/swap logs; EdgeMLP first; report OOM honestly |
| **Edge-IIoT shard does not fit on ESP** | Physical training on full shard impossible in 8 MB PSRAM | Use optional microSD or profile on a documented prepared subset; do not claim full-shard training otherwise |
| **Dataset absence in repo** | No local raw data; physical experiments need prepared shards | Prepare local shards offline; never commit raw data/splits; document generation script |
| **Noise/horizon target integrity** | Audit C3/C4/M5: targets moved after failures; bounded noise guarantees zero misses | Follow deck D3.1 pre-registration; Gaussian/log-normal CSI; frozen protocol hash; 200-round horizon |
| **Measured energy over-scope** | INA219/PPK2 adds hardware and time with no current claim | Keep simulated TX energy only; add meters only for a new pre-registered claim |

---

## 11. File map and reproducibility

```text
docs/network_arch/
  NETWORK_ARCHITECTURE.md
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

**Status:** This document and the diagrams are new/uncommitted files on `main`. Commit only after review; do not include `runs/`, datasets, splits, or checkpoints.

---

## Appendix A — Models and memory

| Dataset | Model | Params | Verified via | Notes for C port |
| :--- | :--- | --: | :--- | :--- |
| UCI-HAR | `CNN1DTwoBlock`, 1 ch, 6 classes | 22,302 | `build_model("uci_har")` | Conv1d, GroupNorm, MaxPool, adaptive pooling |
| WISDM-W | `CNN1DTwoBlock`, 8 ch, 18 classes, no mean stat | 24,534 | `build_model("wisdm")` | Same kernels, larger channel count |
| Edge-IIoTset | `EdgeIIoTMLP` 46→128→64→15 | 15,247 | `build_model("edge_iiot")` | Linear+ReLU+CE; first C target |

**Budget arithmetic (computed from current `base.yaml` + `budget.py` at `2dec8be`, 100kbps_tight, reserved 448 bits):**

| Tier | Deadline $T_{\max}$ | Access delay | Example $B_{\max}$ (payload bits) | Approx payload bytes |
| :--- | --: | --: | --: | --: |
| Tier 1 ESP32-S3 | 1.5 s | 0.05 s | 144,552 | ~17.6 KB |
| Tier 2 Pi Zero 2 W | 2.0 s | 0.05 s | 194,552 | ~23.7 KB |
| Tier 3 gateway | 2.0 s | 0.05 s | 194,552 | ~23.7 KB |

Dense 1-bit/$d=22{,}302$ is 22,718 bits; dense 2-bit is 45,020 bits; dense 4-bit is 89,624 bits — all fit the Tier 1 budget above under this accounting path. The D3.1 single-budget fix must re-verify these numbers before they are used in C or the paper.

**ESP controller workspace alert:** at $d=24{,}534$, one float32 vector is ~98 KB. Gradient + residual + absolute/residual work buffers + indices + quantization scratch can exceed 512 KB SRAM if allocated naively. Plan PSRAM placement and in-place operations, then measure.

## Appendix B — Glossary

| Term | Meaning |
| :--- | :--- |
| `B_max` | Per-client uplink bit budget for the round |
| `wire_bits` | Exact packed payload size in bits |
| `no_update` | Client sends no model update, with a reason code |
| `sim_*` | Simulated metric from the runner |
| `host_*` | Measured device/server metric |
| `bytes_to_target` | Cumulative wire bytes until the validation target is reached |
| `not_reached` | Right-censored outcome at the horizon |
| RD | Rate–distortion |
| GR | Golomb–Rice coding |
| EF | Error feedback |
| SBC | Single-board computer |
| MCU | Microcontroller unit |
| F10 | Hardware profiling gate in the audit/deck |
| D3.1 | Immediate unification + pre-registered validation step |

## Appendix C — Repository anchors

- `configs/base.yaml` — hardware tiers, tier mixture, deadlines, current compression menu (`[1,2,4,8]`; to be locked to `[1,2,4]` in D3.1).
- `src/heterocomp/types.py` — `HardwareTier`, `SimMetrics`, `HostMetrics`, `NoUpdateReason`.
- `src/heterocomp/systems/hardware.py`, `budget.py` — compute-time and `B_max` equations.
- `src/heterocomp/compression/unified.py` — `UnifiedRDController` and bake-off compressor dispatch.
- `src/heterocomp/compression/wire_bits.py` — exact bit counts and Golomb-Rice index codec.
- `src/heterocomp/compression/quantizer.py` — 1-bit scaled sign, Dual-Init 2-bit Lloyd-Max, mid-tread 4/8-bit.
- `src/heterocomp/fl/runner.py` — in-process PyTorch FL runner; budget, deadline, and logging path.
- `src/heterocomp/fl/server.py` — active-set aggregation function (transport still missing).
- `src/heterocomp/fl/client.py` — telemetry stub (not a Flower runtime).
- `scripts/profile_sbc.py` — profiler; currently legacy controller, must move to `UnifiedRDController`.
- `docs/meeting_dec16/dec16_team_sync.md` — Dec 16 deck and decisions; Slide 9–10 define the paper gates.
- `docs/meeting_dec16/audit_brief/AUDIT.md` — independent audit findings (C1–C5, M1–M10).
- `experiments/BAKEOFF_V1_REPORT.md`, `experiments/BAKEOFF_V2_REPORT.md` — validation bake-off evidence.
