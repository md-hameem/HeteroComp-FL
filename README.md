# HeteroComp-FL

**Deadline- and Energy-Aware Joint Sparsification and Quantization for Non-IID Federated IoT**
Target Venues: *IEEE Internet of Things Journal* (primary, 8-page limit, \$0 APC subscription route) | *Elsevier Ad Hoc Networks* (zero-fee fallback)

Master specification: [docs/specs/heterocomp-fl-blueprint-v3.0.md](docs/specs/heterocomp-fl-blueprint-v3.0.md)
Frozen runtime configuration: [configs/base.yaml](configs/base.yaml)
3-Person Team Workflow & Ownership: [docs/TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md)

---

## Repository Structure

```text
HeteroComp-FL/
├── configs/                 # Frozen Spec v3.0 YAML + Step 0 + ablation overrides
├── docs/
│   ├── TEAM_WORKFLOW.md     # 3-person ownership split, interfaces, & milestones
│   └── specs/               # Audit-hardened Spec v3.0 master blueprint
├── src/heterocomp/
│   ├── config.py            # Typed config loader & Spec v3.0 invariant checks
│   ├── types.py             # Shared dataclasses across all 3 team tracks
│   ├── systems/             # [Track 1] Hardware tiers, radio fading, B_max budget solver
│   ├── fl/                  # [Track 1] Flower 1.45.0 ClientApp / ServerApp runtime
│   ├── compression/         # [Track 2] Joint (k_i, b_i) empirical-MSE controller & EF
│   ├── baselines/           # [Track 2] 7-baseline suite (matched average bytes ±2%)
│   ├── data/                # [Track 3] UCI-HAR, WISDM-P, Edge-IIoTset (Track A & B)
│   ├── models/              # [Track 3] <=25k-param 1D-CNN & MLP models
│   └── eval/                # [Track 3] sim_* vs host_* metrics, right-censoring, plots
├── scripts/                 # Step 0 gate runner, SBC profiler, Windows dev helper
├── tests/                   # Unit & contract tests (run via pytest or unittest)
├── experiments/             # Experiment runbook & censoring log conventions
├── paper/                   # IEEEtran 8-page manuscript & BibTeX
└── data/, splits/, runs/, checkpoints/   # Gitignored local artifacts
```

---

## Quickstart (3-Person Team Setup)

### 1. Initialize Git (if not yet initialized)
```bash
git init -b main
```

### 2. Create Environment & Editable Install
**Linux / macOS / Edge SBC (Raspberry Pi Zero 2 W / Jetson):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
make check
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
.\scripts\dev.ps1 -Task check
```

### 3. Mandatory Step 0 Gate (Before Full Sweeps)
Per Section 8 of Spec v3.0, verify datasets, model parameter caps ($\le 25,000$), and 50-round 1-seed FedAvg convergence **before** running full baseline or ablation sweeps:
```bash
python scripts/run_step0.py --config configs/step0_sanity.yaml
```

---

## Non-Negotiable Spec v3.0 Invariants

1. **Frozen Config:** Never edit `configs/base.yaml` for ablations; place overrides in `configs/ablations/`.
2. **Strict `sim_*` vs. `host_*` Separation:** Never mix simulated IoT latency/bytes/energy with host Flower execution wall-clock timings.
3. **No Fake Imputation (Right-Censoring):** Seeds failing to reach target $\tau_{d,\alpha}$ must log `reached_target=False` and report `"not reached"` with censoring bounds.
4. **Leakage-Free Partitions:** Train-only normalization; subject-wise splits for UCI-HAR and WISDM-P; pre-split column/ordering check on Edge-IIoTset before chunking.
5. **Physical Credibility:** Profile actual controller + Top-$k$ + quantizer latency and RSS memory on a real edge SBC via `scripts/profile_sbc.py`.
