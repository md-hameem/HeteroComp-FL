<div align="center">

# HeteroComp-FL: Deadline-Constrained Mixed-Precision Golomb-Coded Compression for Non-IID Federated IoT

[![CI](https://github.com/md-hameem/HeteroComp-FL/actions/workflows/ci.yml/badge.svg)](https://github.com/md-hameem/HeteroComp-FL/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Spec v3.0+ Hardened](https://img.shields.io/badge/Spec-Protocol%20v7%20Complete%20(804%2F804)-brightgreen.svg)](docs/PROTOCOL_V7.md)

**Official reference implementation and reproducibility package for *HeteroComp-FL***  
Mohammad Hamim ([`0009-0000-9034-9027`](https://orcid.org/0009-0000-9034-9027)), Nurul Hakim Asif ([`0009-0000-8415-0716`](https://orcid.org/0009-0000-8415-0716)), Bishal Poudel ([`0009-0008-5169-9604`](https://orcid.org/0009-0008-5169-9604)), Vaskar Biswas ([`0009-0007-7881-5663`](https://orcid.org/0009-0007-7881-5663))  
*Target Venue: IEEE Internet of Things Journal (Single-Blind, Traditional \$0 APC Route, $\le 8$ Pages, \$175/page > 8 pp)*

[Protocol v7](docs/PROTOCOL_V7.md) • [P2 Master Summary](experiments/P2_MASTER_SUMMARY.md) • [C11 Core](csrc/README.md) • [ESP32-S3 Firmware](firmware/esp32s3/README.md) • [Handbook](PROJECT_HANDBOOK.md) • [Overview](#overview) • [Installation](#installation) • [Datasets](#datasets) • [Reproducibility](#reproducibility--artifact-mapping) • [Research Log](docs/RESEARCH_LOG.md) • [Citation](#citation)

</div>

---

## Project Status

- **Completed Campaign:** **Protocol v7 P2 Evidence Sweep — 100% Complete (`804/804` runs = `132` Validation-only `prep_val` + `633` Test + `30` `stc_capped_gr_02_screened` + `9` fixed `heterocomp_clipped_2b` audit controls, `0` failures).**
- **Stage P1 (C11 Host Core) Verified:** `15/15` codec/wire vectors bit-exact, `4/4` malformed frames rejected, `UCIHarMLP` / `EdgeIIoTMLP` single-step parity within `rtol=1e-5, atol=1e-6`, peak Internal SRAM `134,672` B (`73.1%` of `180 KiB` budget) and PSRAM `3,833,904` B; zero `malloc` in `csrc/src/`. See [`csrc/README.md`](csrc/README.md).
- **Stage P3 (ESP32-S3 Firmware, Host HIL, and INA226 Logger) Verified Pre-Hardware (PR #16 + PR #17):** `101/101` `pytest` passing, including the 15-local-step host HIL workload (`17` commits = `19,929 B` + `3` decays + Round-9 replay idempotency) over TCP `127.0.0.1` (`client_kind: "host_loopback_c11_core"`, `physical_hardware_verified: false`). Permanent GitHub Actions CI (`.github/workflows/esp_idf_build.yml`, `espressif/idf:v5.2.2`) builds all 3 targets with 0 errors and exact split DRAM/IRAM: `esp32s3` `WIFI_TCP` (`823,049 B` / `0xc8f70`, `46%` free, Static DRAM **`35,304 B`** [`.data 18,936 + .bss 16,368`], Static IRAM **`88,050 B`** [`.text 87,023 + .vectors 1,027`], Flash `.text 576,835 B` / `.rodata 138,972 B`), `esp32s3` `STANDALONE` (`292,685 B` / `0x477c0`, `81%` free, Static DRAM **`14,116 B`**, Static IRAM **`64,002 B`**), and `esp32c3_ina226` (`185,286 B` / `0x2d430`, `82%` free, Static DRAM **`8,340 B`**, Static IRAM **`44,610 B`**). Hardware sync & tooling: safe `esp32c3_ina226` pins (`SDA=4, SCL=5, PHASE=6/7`), `ESP32-S3` phase markers (`GPIO10/11`), built-in host C11 1-step/15-step golden parity CRCs (`uci_har`: `0x2128F00C / 0xB5113727`; `edge_iiot`: `0x4A17A2B8 / 0xFEB9E648`), and `scripts/parse_physical_bench.py`. Physical flashing remains pending. See [`firmware/esp32s3/README.md`](firmware/esp32s3/README.md) and [`firmware/esp32c3_ina226/README.md`](firmware/esp32c3_ina226/README.md).
- **Manuscript & Branch Status:** The finalized zero-GPU *IEEE IoT-J* manuscript and 28-table supplement live on branch **`ha-paper-draft`** (parked off `main` until physical `ESP32-S3-DevKitC-1 N8R8` + optional `ESP32-C3/INA226` measurements arrive).
- **Legacy Cutoff-Waste Retraction:** A code audit confirmed that legacy static deadline counters included pre-TX `k = 0` skips without checking `tx_started`; the legacy cutoff-waste comparison is withdrawn, and no `4.8×–5.2×` / `73%–75%` cutoff-waste savings claim is made.
- **Code Verification:** `101/101` `pytest` passing, `mypy src` clean, `ruff check src tests scripts` clean.

### Key Verified Results (Protocol v7, `804` Total Runs — [`experiments/P2_MASTER_SUMMARY.md`](experiments/P2_MASTER_SUMMARY.md))

| Highlight Metric | Result | Comparison / Detail |
| :--- | :--- | :--- |
| **Grand 90-Cell Matched-Byte Val EMA** (`570` runs) | **`72/90`** wins vs. `stc_best_val` (**`+2.82 ± 0.43 pp`**, `n=5` Holm `p = 4.89e-4`, mean-of-ratios `0.635×` bytes) | Unmatched Test vs. `stc_best_val`: `-1.02 pp` (Holm `p = 0.0030`). vs. hindsight `stc_capped_gr_02`: **`-0.55 ± 0.26 pp`** MB Val (Holm `p = 0.0094`), **`+0.17 pp`** unmatched Test (`95% CI [-0.46, +0.80] pp`, Holm `p = 0.988`). |
| **Pooled 4-Way Minimax Regret** (`90` cells) | `heterocomp`: **`+0.0076`** mean / **`+0.0376`** max | vs. `stc_best_val`: `+0.0275` / `+0.0886`; `topk2_capped_gr_05`: `+0.0291` / `+0.0703`; `stc_capped_gr_02`: `+0.0021` / `+0.0281` |
| **Edge-IIoTset B2T** (all 6 regimes, `5/5` reached) | Dirichlet `α=0.1`: `STC-2%` **`1.42×–1.89×`** HC's marginal median | Paired HC wins on `α=0.1`: `5/5` (50k), `4/5` (100k), `2/5` (250k). `STC-2%` achieved lower median KB on Track A (`200.6` vs. `249.1`), `α=0.5` (`911.4` vs. `1212.5`), and RC (`799.7` vs. `869.4`). |
| **Monotonic Online Precision Escalation** (`2b+4b` %) | **`6.64%` → `25.14%`** | `Track A`: `6.64%` → `alpha=0.5`: `20.43%` → `rc_non_iid`: `21.16%` → `alpha=0.1`: `23.85%` → `250kbps_loose`: `24.14%` → `50kbps_extreme`: `25.14%` |
| **No-EF Ablation (`rd_lam32_noef`, `9` pairs)** | `1-bit` collapses **`75.2%` → `2.5%`** | Removing error feedback destroys `1-bit` viability (`[58.0–86.8%]` → `[0.0–7.7%]`); `greedy_mse_lam0` sends **`7.14×`** bytes; `rd_lam10` sends **`3.25×`** bytes |
| **Bidirectional `int8_dl` (`9` pairs)** | **`3.00×`** total `Up+Down` compression | `-0.01 pp` Test diff vs. FP32-DL (`p = 0.9478`); `6/9` matched uplink (`+2.62 pp`, `p = 0.0436`) and `6/9` matched `Up+Down` (`+0.68 pp`, `p = 0.2657`) wins vs. `stc_best_val_int8dl` |

---

## Overview

Heterogeneous IoT deployments combine severely resource-constrained microcontrollers (e.g., `ESP32-S3-DevKitC-1 N8R8`, primary `F10` physical target with **3-of-3 compact `< 3.0 J` models**: shared-kernel `EdgeIIoTMLP` / `UCIHarMLP` plus compact `DSCNN1D`), single-board computers (e.g., `Raspberry Pi Zero 2 W`, optional Python parity via `scripts/profile_sbc.py`), and edge gateways operating over time-varying wireless links (`NB-IoT`, `LTE-M`, `Wi-Fi HaLow`). Existing wireless federated learning (FL) frameworks rely on server-side resource solvers, offline rate maps, or static precision that either misses deadlines or stalls on noisy non-IID updates.

**HeteroComp-FL** eliminates server-side radio-resource optimization via an online, device-local Mixed-Precision Rate-Distortion controller:

1. **Deadline-Constrained Wire-Bit Feasibility ($B_i^{\max}$) with CSI Backoff:** Each client computes its exact payload bit budget from its estimated uplink throughput with a **`0.85` CSI safety backoff** (`F11`), access delay $T_i^{\text{access}}$, and hard uplink deadline $T_{\max}$ (`Energy-Bind = 0.0%` per Audit `F3`, so TX/active energy in Joules is reported strictly as a **measured secondary outcome**).
2. **Lossless Golomb-Rice + Bitmask Parity & Online RD Selection:** Clients use exact lossless wire coding—$\min(\text{golomb\_bits}(\text{sorted\_idx}, d), d) + kb + H$ ($m = 2^{\lfloor \log_2(0.69 d / k) \rfloor}$)—across `{sp_1b, sp_2b, sp_4b}` $\cup$ `{dense_1b, dense_2b}` with **Dual-Init 1-step 2-bit calibration (Proposition 1)** and smooth `k_cap(b)` fade fallback (`0.00%` misses).
3. **Runtime Contraction Guarantee & `Fed-EF` Aggregation:** No active residual norm cap is applied; instead, an explicit runtime check verifies minimum contraction $\delta_{\min} = 0.05$, emitting a 385-bit `no_update` signal with staleness decay ($\rho_{\text{stale}} = 0.9$) only when infeasible, with partial-participation convergence grounded directly in **`Fed-EF`**.
4. **Physical Edge Verification (`F10`):** Primary physical target per Decision #2 ([`docs/network_arch/NOTE.md`](docs/network_arch/NOTE.md)) updated with compact models is **1× `ESP32-S3-DevKitC-1 N8R8`** profiling `UnifiedRDController` + **2-of-3 shared Linear+ReLU MLP kernels (`EdgeIIoTMLP` + `UCIHarMLP`)** and **3-of-3 ESP32-S3-feasible models (`< 3.0 J` Tier-1 compute including `DSCNN1D`)**; a borrowed Raspberry Pi Zero 2 W is optional for separately labeled Python parity (`scripts/profile_sbc.py`) only. All FL simulation experiments execute in native PyTorch ([`src/heterocomp/fl/runner.py`](src/heterocomp/fl/runner.py), `framework: native-pytorch`, `flwr` removed).

---

## System Architecture

```mermaid
flowchart LR
    A["Local SGD Update g_i^t"] --> B["Residual r_i^t = clip99.9(g_i^t + e_i^{t-1})"]
    C["Tier + 0.85 CSI Backoff + T_max"] --> D["Deadline Bit Budget B_i^max"]
    B --> E["Online RD: {sp_1b, sp_2b, sp_4b} U dense + Golomb-Rice/Bitmask"]
    D --> E
    E --> F{"Runtime rel_err <= (1 - 0.05)?"}
    F -- "Yes" --> G["Upload Wire Bits + Update e_i^t (+ Log TX J)"]
    F -- "No" --> I["385-bit no_update + Decay e_i^t = 0.9 e_i^{t-1}"]
    G --> J["Fed-EF Unbiased Active-Set Aggregation"]
```

---

## Repository Layout

```text
HeteroComp-FL/
├── csrc/                         # Stage P1 zero-malloc C11 core (include/, src/, tests/, README.md)
├── firmware/esp32s3/             # Stage P3 ESP-IDF v5.x firmware + host loopback TCP client
├── firmware/esp32c3_ina226/      # Compile-only ESP-IDF v5.x ESP32-C3 INA226 power logger
├── configs/
│   ├── base.yaml                 # Base configuration (default enforce_energy_cap=false, outer_split_seed=null)
│   ├── kaggle.yaml               # Kaggle T4 x2 paths, 4-worker cap, & 11.5h session guard
│   ├── p2_evidence.yaml          # Locked Protocol v7 P2 config (outer_split_seed=13, enforce_energy_cap=true)
│   ├── pilot_v6.yaml             # Locked 144-job, 200-round Validation Pilot v6 (lambda_rd=32.0)
│   ├── pilot_v5.yaml             # Archived 1-seed, 150-round Pilot v5 override
│   ├── step0_sanity.yaml         # 50-round 1-seed pre-flight sanity check override
│   └── ablations/                # Override configs for ablation studies
├── data/                         # Dataset preparation guide (raw files gitignored)
├── docs/
│   ├── figures/                  # Tracked Step D Track A 5-seed PNG plots (15 figures)
│   ├── KAGGLE_GUIDE.md           # Step-by-step Kaggle T4 x2 sharding & auto-resume guide
│   ├── LITERATURE_EVIDENCE_REVIEW.md # 122-paper corpus audit, SOTA matrix, & locked gaps
│   ├── PROTOCOL_V7.md            # Executed Protocol v7 amendment & P2 run specification
│   ├── REPRODUCIBILITY.md        # IEEE Artifact Evaluation & protocol guarantees
│   ├── RESEARCH_LOG.md           # Full chronological research log (Phases 1–19)
│   ├── TEAM_WORKFLOW.md          # 4-author track division, IEEE IoT-J rules & gates
│   ├── meeting_dec16/            # Dec 16 team sync slides (HTML/MD) & SVG/PNG diagrams
│   └── specs/                    # Full Spec v3.0 mathematical & experimental blueprint
├── experiments/                  # P2 633-run reports, frozen prep_val JSONs, Pilot v1–v6, bake-offs, esp32s3_hil_log.json
├── notebooks/
│   ├── kaggle_p2_evidence.ipynb  # Protocol v7 P2 dual-T4 runner (prep_val + 6 Test blocks)
│   ├── kaggle_bakeoff_v2.ipynb   # Path A vs B validation bake-off (sp_1b, k_cap, 0.85 backoff)
│   ├── kaggle_bakeoff_v1.ipynb   # F5 leak audit + 8-compressor Golomb-Rice bake-off
│   ├── kaggle_runner.ipynb       # Official Kaggle GPU T4 x2 full sweep notebook
│   ├── kaggle_pilot_v6.ipynb     # Pre-registered 144-job Pilot v6 Validation sweep notebook
│   ├── kaggle_pilot_v5.ipynb     # 1-seed Kill-Gate Pilot v5 notebook (Stages A, B, C)
│   ├── kaggle_wisdm_diagnostic.ipynb # Kaggle WISDM v2.0 & Edge-IIoTset diagnostic notebook
│   └── archive/                  # Executed Kaggle notebooks preserved for audit
├── paper/                        # IEEEtran 8-page LaTeX manuscript & BibTeX
├── scripts/
│   ├── kaggle_setup.py           # Kaggle environment bootstrapper & T4 diagnostics
│   ├── run_kaggle_sweep.py       # Dual-T4 sharded sweep runner with auto-resume
│   ├── run_validation_bakeoff.py # Validation-only bakeoff_v1 & F5 leak audit runner
│   ├── run_bakeoff_v2.py         # Validation-only bakeoff_v2 runner
│   ├── run_p2_evidence.py        # Protocol v7 P2 block runner with frozen stc_best_val guard
│   ├── select_stc_best_val.py    # Pre-Test 12-arm Validation-only stc_best_val selector
│   ├── eval_p2_report.py         # Per-block P2 evaluator (Minimax Regret, Waste, Paired CIs)
│   ├── build_p2_master_summary.py # Deterministic 633-run P2 master summary aggregator
│   ├── run_pilot_v6.py           # Pre-registered 144-job Pilot v6 runner & Kill/D3.2 report
│   ├── run_precheck.py           # Stage 1B compact-model & lambda_rd validation calibration
│   ├── run_pilot_v5.py           # Validation-only lambda_rd + Pilot v5 Stages A/B/C runner
│   ├── run_data_diagnostic.py    # WISDM-P/W 4-variant & Edge-IIoTset F1 diagnostic script
│   ├── run_step0.py              # Step 0 model-budget & dataset pre-flight verifier
│   ├── profile_sbc.py            # Physical edge SBC latency benchmark harness
│   ├── export_golden_vectors.py  # Deterministic Stage P1 golden vector/fixture exporter (--check)
│   ├── esp32_hil_server.py       # Stage P3 host HIL TCP server (HCP3, ACK/NACK/replay/CRC)
│   └── dev.ps1                   # Windows PowerShell helper
├── src/heterocomp/
│   ├── config.py                 # YAML loader + env overrides + Spec v3.0 validator
│   ├── types.py                  # Shared typed dataclasses across modules
│   ├── runtime/                  # Kaggle T4 x2 job sharding, auto-resume, & time guard
│   ├── systems/                  # Hardware tiers, radio fading, exact B_max solver
│   ├── fl/                       # Native PyTorch FL simulation runner & server aggregation
│   ├── compression/              # Wire-bit accounting, quantizer, rate-distortion controller
│   ├── baselines/                # 11 registered baselines (registry & matched budgets)
│   ├── data/                     # Leakage-free subject/chunk splitters & Dirichlet skew
│   ├── models/                   # <=25k-parameter 1D-CNN & MLP architectures
│   └── eval/                     # EMA target tracking, right-censoring, figure helpers
├── tests/                        # Unit/contract suite + golden/ fixtures & C11/ESP32 HIL tests
├── CITATION.cff                  # GitHub machine-readable citation metadata (4 co-authors)
├── LICENSE                       # MIT License
├── PROJECT_HANDBOOK.md           # All-in-one co-author onboarding & status handbook
├── pyproject.toml                # PEP 621 package & ruff/pytest/mypy config
├── requirements.txt              # Pinned runtime dependencies
└── requirements-dev.txt          # Runtime + test/lint/typing dependencies
```

---

## Installation

### Prerequisites
- **OS:** Linux (Ubuntu 22.04+ / Raspberry Pi OS / JetPack), Windows 10/11, or macOS
- **Python:** 3.11+ (constrained `>=3.11,<4.0`, tested on Python 3.11 & 3.13)
- **Key Dependencies:** `torch>=2.2.0`, `numpy>=1.26.0`, `scipy>=1.11.0`, `scikit-learn>=1.4.0`, `pandas>=2.1.0` (`framework: native-pytorch`; `flwr` removed)

### Setup

```bash
git clone https://github.com/md-hameem/HeteroComp-FL.git
cd HeteroComp-FL

# Create virtual environment
python -m venv .venv
# Linux/macOS/SBC: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -r requirements-dev.txt
pip install -e . --no-deps
```

### Verification Suite

Run linting, static type checks, deterministic golden-vector export check, and all unit/contract/host-HIL tests:

```bash
ruff check src tests scripts
mypy src
python scripts/export_golden_vectors.py --check
pytest -q
```

`pytest -q` includes the Stage P1 C11 golden-parity host harness (`tests/test_c11_parity.py`, auto-compiles `csrc/src/*.c` with strict flags) and the Stage P3 host-loopback TCP HIL tests (`tests/test_esp32_tcp_protocol.py`, auto-compiles the host client against the same C11 core).

### Cloud Execution on Kaggle (`GPU T4 x2`)

Full multi-seed simulation sweeps are configured to run on Kaggle's free **GPU T4 x2** environment (`configs/kaggle.yaml`, `2 × 16 GB VRAM`, `4 vCPUs`, `~29–30 GB RAM`, `12h` commit limit) with dual-GPU sharding, `11.5h` session timeout protection, and automatic resume via `summary.json`:

1. Import [`notebooks/kaggle_runner.ipynb`](notebooks/kaggle_runner.ipynb) directly from GitHub into Kaggle (**Accelerator: GPU T4 x2**, **Internet: On**).
2. Attach your dataset bundle under `/kaggle/input/<slug>` (or set `HETEROCOMP_DATA_ROOT`).
3. Bootstrap dependencies and run Step 0 + sharded sweep preview:
   ```bash
   python scripts/kaggle_setup.py --config configs/kaggle.yaml --install-deps
   python scripts/run_step0.py --config configs/kaggle.yaml
   CUDA_VISIBLE_DEVICES=0 python scripts/run_kaggle_sweep.py --config configs/kaggle.yaml --shard-index 0 --num-shards 2 --dry-run
   ```
4. Follow the full quota, sharding, and cross-session archiving workflow in [`docs/KAGGLE_GUIDE.md`](docs/KAGGLE_GUIDE.md). Note that physical `F10` hardware profiling targets **1× `ESP32-S3-DevKitC-1 N8R8`** profiling `UnifiedRDController` + shared Linear+ReLU MLP kernels on **2-of-3 MLP (`EdgeIIoTMLP` + `UCIHarMLP`)** and **3-of-3 compact `< 3.0 J` models**, with optional Pi Zero 2 W Python parity via `scripts/profile_sbc.py`. Stage P3 firmware behavior has been verified on host C11 loopback and by compile-only ESP-IDF v5.2.2 builds for ESP32-S3 and ESP32-C3; physical flashing and on-board measurement remain pending board access (`physical_hardware_verified: false`).

---

## Datasets

All evaluations use public **CC BY 4.0** benchmarks with strictly train-only normalization and leakage-free client partitioning. Detailed download, checksum, and split instructions are documented in [`data/README.md`](data/README.md).

| Dataset | Task & Metric | Model ($\le 25\text{k}$ Params) | Track A (Natural) | Track B (Dirichlet $\alpha \in \{0.1, 0.5\}$) |
| :--- | :--- | :--- | :---: | :---: |
| **UCI-HAR** | 6-class HAR (Accuracy) | `UCIHarMLP(561 -> 32 -> 32 -> 6)` (`19,238` params) | 21 train / 4 val / 5 test subjects ($K=7$) | $N=100, K=20$ |
| **WISDM v2.0** (`WISDM-W`, Watch @ 20 Hz, 8 ch) | 18-class HAR (Accuracy) | `DSCNN1D+GN+Stats` (`11,218` params, no `ch_mean`) | 35 train / 8 val / 8 test subjects ($K=12$) | $N=100, K=20$ (synthetic Dirichlet) |
| **Edge-IIoTset** (`F5` leak-free, `46` exact features) | 15-class IIoT IDS (Macro-F1) | MLP `46->128->64->15` (`15,247` params, $w_{\text{idx}}=14$) | 10 / 2 / 3 contiguous blocks (`1,885,728` deduped rows, `'0'`/`'0.0'` canonicalized, `0` cross-split dupes) | $N=100, K=20$ (synthetic Dirichlet) |

---

## Reproducibility & Artifact Mapping

Per our [Reproducibility & Artifact Checklist](docs/REPRODUCIBILITY.md), every run enforces:
- **Frozen Hyperparameters:** All main runs inherit directly from [`configs/base.yaml`](configs/base.yaml) (with Pilot v6 locking canonical `lambda_rd = 32.0` / $\lambda_{\text{bpp}} = 1.0$ via [`configs/pilot_v6.yaml`](configs/pilot_v6.yaml) and Validation-only SHA-256 config hash per `F6`) across fixed seeds `[13, 29, 47, 71, 101]`.
- **Telemetry Separation & Accounting:** Simulated IoT compute/transmission/energy (`sim_*`, using measured forward+backward FLOPs `0.079 / 0.581 / 0.078` MFLOPs/sample across our 3-of-3 `< 3.0 J` compact models) and host wall-clock timing (`host_*`) are logged independently. `bytes_to_target` is strictly **`uplink_only`** (`total_sim_downlink_bytes` logged separately), and TX+compute energy (`sim_energy_j`) is reported as a measured secondary outcome.
- **Right-Censoring Integrity:** Runs failing to reach the zero-miss `fedavg_ref` target $\tau_{d,\alpha}$ within max rounds are logged with `reached_target=False` and censoring bounds—never dropped or imputed.

| Paper Artifact | Description | Verification / Command | Status |
| :--- | :--- | :--- | :---: |
| **Contract & Budget Checks** | Golomb-Rice wire coding, `F5` Edge-IIoT leak guard, split RNG CRN, `outer_split_seed`, `rc_non_iid`, `downlink_int8`, P2 guards, C11/ESP32-HIL host tests | `pytest -q` | Verified (**`97 passed`**) |
| **Protocol v7 `prep_val` Freeze** | `132/132` Val-only runs (`60` anchors + `72` `stc_best_val` grid), SHA-256 `d0663cae...` | `python scripts/run_p2_evidence.py --block prep_val` | Done ([`stc_best_val_frozen.json`](experiments/stc_best_val_frozen.json)) |
| **Protocol v7 P2 Evidence (`633` Test Runs)** | `main` (`240`), `radios` (`150`), `alpha05` (`120`), `rc_non_iid` (`60`), `ablations` (`45`), `int8_dl` (`18`) | `python scripts/build_p2_master_summary.py --run-root <dir>` | Done ([`P2_MASTER_SUMMARY.md`](experiments/P2_MASTER_SUMMARY.md)) |
| **Stage P1 Host C11 Core** | Zero-`malloc` C11 codec/controller/MLP/wire core; `15/15` codec/wire bit-exact, `4/4` malformed rejected, `2/2` MLP parity within `rtol=1e-5, atol=1e-6`; peak SRAM `134,672` B / `180 KiB`, PSRAM `3,833,904` B | `python scripts/export_golden_vectors.py --check`; `pytest tests/test_c11_parity.py -q` | Verified (host GCC 13.2.0; [`csrc/README.md`](csrc/README.md)) |
| **Stage P3 ESP32-S3 Firmware, HIL & INA226 Logger** | ESP-IDF v5.x S3 client + `HCP3` host HIL server; ACK/NACK, replay, bad-CRC, EF checks; 20-round host-loopback log (`99` simulator clients); ESP32-C3 INA226 logger (compile-only) | `pytest tests/test_esp32_tcp_protocol.py -q`; compile commands in [`firmware/esp32s3/README.md`](firmware/esp32s3/README.md) and [`firmware/esp32c3_ina226/README.md`](firmware/esp32c3_ina226/README.md) | Host loopback + both ESP-IDF v5.2.2 builds verified (`physical_hardware_verified: false`); physical flash/measurement pending |
| **Validation Bake-Offs `v1` & `v2`** | `F5` leak fix (`PASS`), `65 + 35` Validation-only runs (`0.00%` misses `35/35`, `stc_capped_gr` fails `WISDM-W`, `unified_rd_v2_lam10` `-37.8%` mean `b2t`) | [`experiments/BAKEOFF_V2_REPORT.md`](experiments/BAKEOFF_V2_REPORT.md), [`BAKEOFF_V1_REPORT.md`](experiments/BAKEOFF_V1_REPORT.md) | Archived (`Validation Only`) |
| **Physical Edge Benchmark (`F10`)** | **1× `ESP32-S3-DevKitC-1 N8R8`** (`UnifiedRDController` + shared Linear+ReLU MLP kernels on **2-of-3 MLP (`EdgeIIoTMLP` + `UCIHarMLP`)** & **3-of-3 compact `< 3.0 J` models**); optional Pi Zero 2 W Python parity | `python scripts/profile_sbc.py --dim 15247 --iters 50`; `idf.py build` per firmware READMEs | Host CPU + host loopback + compile-only ESP-IDF builds verified; **physical flash/power profiling pending** |

### Protocol v7 P2 Reproducibility Commands

```bash
# Run any P2 block (Kaggle T4 x2 wrapper: notebooks/kaggle_p2_evidence.ipynb)
python scripts/run_p2_evidence.py --config configs/p2_evidence.yaml --block main --num-shards 2 --shard-index 0
python scripts/eval_p2_report.py --config configs/p2_evidence.yaml --block main --run-root <runs_p2_evidence>
python scripts/build_p2_master_summary.py --config configs/p2_evidence.yaml --run-root <runs_p2_evidence>
```

### Stage P1 C11 Parity & Stage P3 Firmware / HIL Commands

```bash
# Stage P1: regenerate/check deterministic golden vectors & fixtures, then run host parity
python scripts/export_golden_vectors.py --check
python -m pytest tests/test_c11_parity.py -q

# Stage P3: host TCP HIL loopback (20 rounds, 99 simulator clients, injected NACKs, replay, bad CRC)
python scripts/esp32_hil_server.py --host 0.0.0.0 --port 9000 --hil-rounds 20 --dataset uci_har \
  --inject-nack-rounds 5,12 --replay-rounds 9 --sim-clients 99 \
  --save-log experiments/esp32s3_hil_log.json
python -m pytest tests/test_esp32_tcp_protocol.py -q

# Stage P3 compile-only ESP-IDF v5.x builds (no board attached, never flashed)
export IDF_SKIP_CHECK_SUBMODULES=1
# Source the export script from your ESP-IDF installation.
. /path/to/esp-idf/export.sh
(cd firmware/esp32s3 && idf.py set-target esp32s3 && idf.py build && idf.py size)
(cd firmware/esp32c3_ina226 && idf.py set-target esp32c3 && idf.py build && idf.py size)

# Stage P3 physical target (NOT yet run here; requires ESP32-S3-DevKitC-1 N8R8)
# idf.py -p COMx flash monitor   # after checking menuconfig host/Wi-Fi credentials
```

See [`csrc/README.md`](csrc/README.md) and [`firmware/esp32s3/README.md`](firmware/esp32s3/README.md) for build flags, arena budgets, `HCP3` framing, and hardware-toolchain steps.

---

## Literature Positioning & Locked Research Gaps

Grounded in our deduplicated [122-Paper Literature & Evidence Review](docs/LITERATURE_EVIDENCE_REVIEW.md) (plus its **Dec 14, 2026 External Audit Addendum**), **HeteroComp-FL** addresses two locked research gaps:

- **Primary Gap (`G001` — Path A Hardened):** No single-tier digital FL method performs **client-local online mixed-precision Top-$k$ + bit-width selection ($b_i \in \{1, 2, 4\}$)** using lossless **Golomb-Rice + bitmask** wire coding to respect hard CSI-backed wireless uplink deadlines ($T_{\max}$, `0.85` CSI backoff), paired with **Dual-Init 2-bit self-calibration (Proposition 1)** and runtime-verified contractive error feedback (`Fed-EF`) on non-IID IoT data.
  - *Differentiation vs. closest baselines:* **STC** (*IEEE TNNLS* 2020) uses static 1-bit ternary (stalls on `WISDM-W` when budget-capped); **AnycostFL** (*IEEE INFOCOM* 2023) relies on an offline channel-rate map without gradient-tail distortion or runtime $\delta_{\min}$; **SQFL** (*IEEE OJ-COMS* 2024) & **JointSQ** (*CVPR* 2024) omit Golomb-Rice/Dual-Init 2-bit IoT deadline parity; **GRACE-FL** (*IEEE TAI* 2025) & **EFSkip** (*AAAI* 2025) omit online mixed-precision intra-round deadline adaptation; **FL-CATE** (*IEEE IoT-J* 2025) is FP32-only; **FedSparQ** (*IEEE FLTA* 2025) fixes FP16; **FedAdaptQ** (*IEEE DCHPC* 2026) omits EF; **adaMC** (*IEEE IoT-J* 2025) adds +2 MB aux nets; **LAQ-HC** & **FedRIC** require server-side solvers.
- **Secondary Evaluation Gap (`G003`):** Multi-domain non-IID IoT sensor and leak-free intrusion benchmarks (`UCI-HAR`, `WISDM-W`, `Edge-IIoTset` `F5`-clean) under unified Golomb-Rice wire accounting, tight deadlines, right-censored `uplink_only` `bytes_to_target`, and physical `ESP32-S3` `Edge-IIoTset` (`F10`) profiling.

---

## Baselines

All 11 registered baselines in [`src/heterocomp/baselines/registry.py`](src/heterocomp/baselines/registry.py) (`fedavg`, `fedprox`, `scaffold`, `topk`, `qsgd`, `fedsparq`, `adamc`, `topk4_fixed`, `topk4_capped`, `fl_cate`, `fedadaptq`) plus the lossless Golomb-Rice bake-off competitors (`fedavg_ref`, `dense_sign_ef`, `dense_2bit_ef`, `sparse_02_8b_ef`, `stc_golomb_ef`, `stc_capped_gr`, `topk2_capped_gr`, `topk4_capped_gr`, `anycost_rate_map`) are documented in [`docs/LITERATURE_EVIDENCE_REVIEW.md`](docs/LITERATURE_EVIDENCE_REVIEW.md) and [`experiments/README.md`](experiments/README.md).

---

## Citation

If you find this repository or benchmark specification useful in your research, please cite our work (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{hamim2026heterocompfl,
  author  = {Hamim, Mohammad and Asif, Nurul Hakim and Poudel, Bishal and Biswas, Vaskar},
  title   = {HeteroComp-FL: Deadline-Constrained Mixed-Precision Golomb-Coded Compression for Non-IID Federated IoT},
  journal = {IEEE Internet of Things Journal},
  year    = {2026},
  note    = {Manuscript in preparation; code available at \url{https://github.com/md-hameem/HeteroComp-FL}}
}
```

---

## License & Acknowledgments

This codebase is released under the [MIT License](LICENSE). All referenced datasets remain under their respective CC BY 4.0 licenses. For contributor conventions, see [CONTRIBUTING.md](CONTRIBUTING.md) and [TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md).
