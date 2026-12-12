<div align="center">

# HeteroComp-FL: Deadline- and Energy-Aware Joint Sparsification and Quantization for Non-IID Federated IoT

[![CI](https://github.com/md-hameem/HeteroComp-FL/actions/workflows/ci.yml/badge.svg)](https://github.com/md-hameem/HeteroComp-FL/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Flower 1.45.0](https://img.shields.io/badge/Flower-1.45.0-blue.svg)](https://flower.ai/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Spec v3.0](https://img.shields.io/badge/Spec-v3.0%20Audit--Hardened-blueviolet.svg)](configs/base.yaml)

**Official reference implementation and reproducibility package for *HeteroComp-FL***  
Mohammad Hamim, Bishal Poudel, Vaskar Biswas  
*Target Venue: IEEE Internet of Things Journal (Manuscript in Preparation)*

[Overview](#overview) • [System Architecture](#system-architecture) • [Installation](#installation) • [Datasets](#datasets) • [Reproducibility](#reproducibility--artifact-mapping) • [Research Log](docs/RESEARCH_LOG.md) • [Citation](#citation)

</div>

---

## Overview

Heterogeneous IoT deployments combine severely resource-constrained microcontrollers (e.g., ESP32-S3), single-board computers (e.g., Raspberry Pi Zero 2 W), and edge gateways operating over time-varying wireless links (NB-IoT, LTE-M, Wi-Fi HaLow). Existing wireless federated learning (FL) frameworks either rely on centralized server-side mixed-integer / resource-block solvers or adapt compression without enforcing hard per-round latency and energy budgets.

**HeteroComp-FL** eliminates server-side radio-resource optimization via a lightweight, device-local joint compression controller:

1. **Exact Wire-Bit Feasibility ($B_i^{\max}$):** Each client computes its exact allowable payload bit budget from its instantaneous uplink throughput $R_i(t)$, access delay $T_i^{\text{access}}$, post-compute uplink deadline $T_{\max}$, and per-round energy cap $E_{\max,i}$, reserving 448 bits for header and metadata and accounting for the exact index-list vs. dense-bitmask crossover at $k/d = 1/\lceil\log_2 d\rceil$.
2. **Joint $(k_i, b_i)$ Selection by Exact Empirical MSE:** Instead of analytic uniform-quantization approximations that overestimate distortion on heavy-tailed gradients, each client performs a single descending $\text{Top-}k$ sort and selects $b_i^* \in \{2, 4, 8\}$ minimizing exact empirical MSE $\|r_i^t - \hat{g}_i^{(b)}\|_2^2$.
3. **Guaranteed Contraction & Explicit Dropout Handling:** A clamped scalar guard $\alpha_i^* \in [0, 1.0]$ enforces $\delta_{\min} = 0.05$ contraction without non-IID step amplification; infeasible rounds emit a 385-bit `no_update` signal with residual staleness decay ($\rho_{\text{stale}} = 0.9$) and norm capping ($5.0\,\|g_i^t\|_2$).
4. **Physical Edge Verification:** Controller runtime and peak memory are benchmarked directly on physical edge SBC hardware alongside Flower (`flwr==1.45.0`) simulation traces.

---

## System Architecture

```mermaid
flowchart LR
    A["Local SGD Update g_i^t"] --> B["Error Residual r_i^t = g_i^t + e_i^(t-1)"]
    C["Tier Profile + Radio R_i(t)"] --> D["Exact Payload Budget B_i^max"]
    B --> E["Single Top-k Sort + b in {2,4,8}"]
    D --> E
    E --> F{"Empirical MSE <= (1 - delta_min)||r_i^t||^2?"}
    F -- "Yes" --> G["Transmit (k_i*, b_i*) + Update e_i^t"]
    F -- "No -> Clamp alpha_i* in [0,1]" --> H{"Contraction Satisfied?"}
    H -- "Yes" --> G
    H -- "No" --> I["Emit 385-bit no_update + Decay e_i^t = 0.9 e_i^(t-1)"]
    G --> J["Unbiased Active-Set Server Aggregation"]
```

---

## Repository Layout

```text
HeteroComp-FL/
├── configs/
│   ├── base.yaml                 # Frozen Spec v3.0 configuration (single source of truth)
│   ├── kaggle.yaml               # Kaggle T4 x2 paths, 4-worker cap, & 11.5h session guard
│   ├── step0_sanity.yaml         # 50-round 1-seed pre-flight sanity check override
│   └── ablations/                # Override configs for ablation studies
├── data/                         # Dataset preparation guide (raw files gitignored)
├── docs/
│   ├── figures/                  # Tracked Step D Track A 5-seed PNG plots (15 figures)
│   ├── KAGGLE_GUIDE.md           # Step-by-step Kaggle T4 x2 sharding & auto-resume guide
│   ├── LITERATURE_EVIDENCE_REVIEW.md # 122-paper corpus audit, SOTA matrix, & locked gaps
│   ├── REPRODUCIBILITY.md        # IEEE Artifact Evaluation & protocol guarantees
│   ├── RESEARCH_LOG.md           # Full chronological research log, findings, & diagnostics
│   ├── TEAM_WORKFLOW.md          # Contributor track division & shared interfaces
│   └── specs/                    # Full Spec v3.0 mathematical & experimental blueprint
├── experiments/                  # Runbook, censoring logs, Pilot v1–v4, & Step D reports
├── notebooks/
│   ├── kaggle_runner.ipynb       # Official Kaggle GPU T4 x2 notebook template
│   └── archive/                  # Executed Kaggle pilot notebooks preserved for audit
├── paper/                        # IEEEtran 8-page LaTeX manuscript & BibTeX
├── scripts/
│   ├── kaggle_setup.py           # Kaggle environment bootstrapper & T4 diagnostics
│   ├── run_kaggle_sweep.py       # Dual-T4 sharded sweep runner with auto-resume
│   ├── run_step0.py              # Step 0 model-budget & dataset pre-flight verifier
│   ├── profile_sbc.py            # Physical edge SBC latency benchmark harness
│   └── dev.ps1                   # Windows PowerShell helper
├── src/heterocomp/
│   ├── config.py                 # YAML loader + env overrides + Spec v3.0 validator
│   ├── types.py                  # Shared typed dataclasses across modules
│   ├── runtime/                  # Kaggle T4 x2 job sharding, auto-resume, & time guard
│   ├── systems/                  # Hardware tiers, radio fading, exact B_max solver
│   ├── fl/                       # Flower 1.45.0 ClientApp / ServerApp components
│   ├── compression/              # Wire-bit accounting, quantizer, joint controller
│   ├── baselines/                # 7-baseline parity registry (matched bytes +-2%)
│   ├── data/                     # Leakage-free subject/chunk splitters & Dirichlet skew
│   ├── models/                   # <=25k-parameter 1D-CNN & MLP architectures
│   └── eval/                     # EMA target tracking, right-censoring, figure helpers
├── tests/                        # Unit & Spec v3.0 contract verification suite
├── CITATION.cff                  # GitHub machine-readable citation metadata
├── LICENSE                       # MIT License
├── pyproject.toml                # PEP 621 package & ruff/pytest/mypy config
├── requirements.txt              # Pinned runtime dependencies
└── requirements-dev.txt          # Runtime + test/lint/typing dependencies
```

---

## Installation

### Prerequisites
- **OS:** Linux (Ubuntu 22.04+ / Raspberry Pi OS / JetPack), Windows 10/11, or macOS
- **Python:** 3.10+ (tested on Python 3.11 & 3.13)
- **Key Dependencies:** `flwr==1.45.0`, `torch>=2.2.0`, `numpy>=1.26.0`, `scipy>=1.11.0`, `scikit-learn>=1.4.0`, `pandas>=2.1.0`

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

Run linting, static type checks, and all unit/contract tests:

```bash
ruff check src tests scripts
mypy src
pytest -q
```

### Cloud Execution on Kaggle (`GPU T4 x2`)

Full multi-seed simulation sweeps are configured to run on Kaggle's free **GPU T4 x2** environment (`configs/kaggle.yaml`, `2 × 16 GB VRAM`, `4 vCPUs`, `~29–30 GB RAM`, `12h` commit limit) with dual-GPU sharding, `11.5h` session timeout protection, and automatic resume via `summary.json`:

1. Import [`notebooks/kaggle_runner.ipynb`](notebooks/kaggle_runner.ipynb) directly from GitHub into Kaggle (**Accelerator: GPU T4 x2**, **Internet: On**).
2. Attach your dataset bundle under `/kaggle/input/<slug>` (or set `HETEROCOMP_DATA_ROOT`).
3. Bootstrap `flwr==1.45.0` and run Step 0 + sharded sweep preview:
   ```bash
   python scripts/kaggle_setup.py --config configs/kaggle.yaml --install-deps
   python scripts/run_step0.py --config configs/kaggle.yaml
   CUDA_VISIBLE_DEVICES=0 python scripts/run_kaggle_sweep.py --config configs/kaggle.yaml --shard-index 0 --num-shards 2 --dry-run
   ```
4. Follow the full quota, sharding, and cross-session archiving workflow in [`docs/KAGGLE_GUIDE.md`](docs/KAGGLE_GUIDE.md). Note that physical SBC profiling (`scripts/profile_sbc.py`) still runs separately on real edge hardware (Raspberry Pi Zero 2 W / Jetson).

---

## Datasets

All evaluations use public **CC BY 4.0** benchmarks with strictly train-only normalization and leakage-free client partitioning. Detailed download, checksum, and split instructions are documented in [`data/README.md`](data/README.md).

| Dataset | Task & Metric | Model ($\le 25\text{k}$ Params) | Track A (Natural) | Track B (Dirichlet $\alpha \in \{0.1, 0.5\}$) |
| :--- | :--- | :--- | :---: | :---: |
| **UCI-HAR** | 6-class HAR (Accuracy) | GroupNorm+Stats 1D-CNN (`22,302` params) | 21 train / 4 val / 5 test subjects ($K=7$) | $N=100, K=20$ |
| **WISDM v2.0** (`WISDM-P`) | 18-class HAR (Accuracy, Macro-F1) | GroupNorm+Stats 1D-CNN (`24,302` params) | 35 train / 8 val / 8 test subjects ($K=12$) | $N=100, K=20$ |
| **Edge-IIoTset** | 15-class IIoT IDS (Macro-F1) | MLP `61->128->64->15` (`17,167` params) | 10 train / 2 val / 3 test chunks ($K=5$) | $N=100, K=20$ |

---

## Reproducibility & Artifact Mapping

Per our [Reproducibility & Artifact Checklist](docs/REPRODUCIBILITY.md), every run enforces:
- **Frozen Hyperparameters:** All main runs inherit directly from [`configs/base.yaml`](configs/base.yaml) across fixed seeds `[13, 29, 47, 71, 101]`.
- **Telemetry Separation:** Simulated IoT compute/transmission/energy (`sim_*`) and host wall-clock timing (`host_*`) are logged independently.
- **Right-Censoring Integrity:** Runs failing to reach the relative target $\tau_{d,\alpha}$ within 200 rounds are logged with `reached_target=False` and reported as `"not reached"` with censoring bounds—never dropped or imputed.

| Paper Artifact | Description | Verification / Command | Status |
| :--- | :--- | :--- | :---: |
| **Contract & Budget Checks** | Wire-bit crossover, $B_i^{\max}$, $\le 25\text{k}$ models, censoring | `pytest -q` | Verified (22/22 tests pass) |
| **Step 0 Gate** | Dataset schema check & model parameter audit | `python scripts/run_step0.py --config configs/step0_sanity.yaml` | Verified (Kaggle T4 x2 + 50r FedAvg across all 3 datasets) |
| **Physical SBC Benchmark** | Real edge controller + Top-$k$ latency (ms) | `python scripts/profile_sbc.py --dim 24302 --iters 50` | CPU verified (`0.380 ms` grad; `0.548–0.723 ms` SBC); hardware SBC queued |
| **Pilot & Track A 5-Seed Gate** | 5-seed `track_a` (`500kbps` + `100kbps`, 11 methods) + 4 ablations | See [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) & [`experiments/STEP_D_TRACK_A_REPORT.md`](experiments/STEP_D_TRACK_A_REPORT.md) | 450 runs done (`0.04–0.31%` miss; `delta_suff` tuning + Track B next) |
| **Tables I–IV & Figs. 1–4** | 7-baseline comparison, ablations, miss rate vs. $T_{\max}$ | See [`experiments/README.md`](experiments/README.md) | Track A (`330`) + Ablations (`120`) done; Track B next |

---

## Literature Positioning & Locked Research Gaps

Grounded in our deduplicated [122-Paper Literature & Evidence Review](docs/LITERATURE_EVIDENCE_REVIEW.md) (covering 63 located unique papers through Oct 2026), **HeteroComp-FL** addresses two locked research gaps:

- **Primary Gap (`G001`):** No single-tier digital FL method enables resource-constrained IoT clients to locally select *both* per-client Top-$k$ sparsity $k_i$ and quantization bit-width $b_i \in \{2,4,8\}$ in closed form to minimize exact wire-bit distortion under simultaneous hard per-round deadline ($T_{\max}$) and device energy ($E_{\max,i}$) constraints with staleness-aware contractive error feedback.
  - *Differentiation vs. closest 2024–2026 methods:* **Wang et al.** (*ICCC* 2024) forces uniform bit-width $b$ without EF under centralized TDMA/DVFS; **ANC** (*IEEE TMC* 2024) fixes 10% sparsity via server OFDMA RB matching; **FL-CATE** (*IEEE IoT-J* 2025) is FP32 sparsification-only without hard $(T_{\max}, E_{\max})$ caps; **FedSparQ** (`arXiv:2511.05591`) uses fixed FP16 without deadline/energy feasibility; **FedAdaptQ** (*IEEE DCHPC* 2026) omits EF and deadline/energy modeling; **adaMC** (*IEEE IoT-J* 2025) is FP32 sparsification-only with +2 MB auxiliary networks; **LAQ-HC** (*IEEE TMC* 2026) and **FedRIC** (`arXiv:2610.20530`) rely on server-side knapsack/O-RAN resource allocation without joint $(k_i, b_i)$ + EF.
- **Secondary Evaluation Gap (`G003`):** Prior adaptive wireless compression studies evaluate predominantly on IID or small-client vision tasks, leaving multi-domain non-IID IoT sensor and intrusion benchmarks (`UCI-HAR`, `WISDM-P`, `Edge-IIoTset`) under-evaluated under matched $(T_{\max}, E_{\max,i})$ constraints.

---

## Baselines

Seven core baselines are registered in [`src/heterocomp/baselines/registry.py`](src/heterocomp/baselines/registry.py), with compression baselines using error feedback and calibrated to match HeteroComp-FL's average uploaded bytes within $\pm 2\%$:

- **Uncompressed / Non-IID Optimization:** `FedAvg`, `FedProx`, `SCAFFOLD`
- **Classical Compressed + EF:** `Top-k + EF`, `QSGD + EF` ($b=4$)
- **2025 SOTA Adaptive Compressors:** `FedSparQ` (`arXiv:2511.05591`), `adaMC` (*IEEE IoT-J*, 2025)

In addition, per the `G001` decisive falsification protocol in [`docs/LITERATURE_EVIDENCE_REVIEW.md`](docs/LITERATURE_EVIDENCE_REVIEW.md) and [`experiments/README.md`](experiments/README.md), we benchmark against **FL-CATE** (*IEEE IoT-J* 2025), **FedAdaptQ** (2026, on UCI-HAR), and a **Top-$k$ + fixed 4-bit + EF** ablation under matched $(T_{\max}, E_{\max,i})$ budgets.

---

## Citation

If you find this repository or benchmark specification useful in your research, please cite our work (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{hamim2026heterocompfl,
  author  = {Hamim, Mohammad and Poudel, Bishal and Biswas, Vaskar},
  title   = {HeteroComp-FL: Deadline- and Energy-Aware Joint Sparsification and Quantization for Non-IID Federated IoT},
  journal = {IEEE Internet of Things Journal},
  year    = {2026},
  note    = {Manuscript in preparation; code available at \url{https://github.com/md-hameem/HeteroComp-FL}}
}
```

---

## License & Acknowledgments

This codebase is released under the [MIT License](LICENSE). All referenced datasets remain under their respective CC BY 4.0 licenses. For contributor conventions, see [CONTRIBUTING.md](CONTRIBUTING.md) and [TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md).
