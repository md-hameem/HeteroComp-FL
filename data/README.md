# Dataset Preparation & Partitioning Guide

Raw datasets are **not** committed to this repository. Download the three public **CC BY 4.0** datasets below into `./data/` before running Step 0 or full experiments.

---

## 1. Directory Layout

```text
data/
├── uci_har/          # UCI Human Activity Recognition Using Smartphones
├── wisdm/            # WISDM Smartphone & Smartwatch Activity & Biometrics (UCI ID 507)
└── edge_iiot/        # Edge-IIoTset Cyber Security Dataset (61 selected features CSV)
```

---

## 2. Dataset Specifications & Leakage-Free Rules

| Dataset | License | Split Rule | Normalization | Track A ($N_{\text{train}}, K$) | Track B ($N_{\text{train}}, K$) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **UCI-HAR** | CC BY 4.0 | Disjoint subject-wise: **21 train / 4 val / 5 test** (30 total) | Train-only statistics | $(21, 7)$ | $(100, 20)$, Dirichlet $\alpha \in \{0.1, 0.5\}$ |
| **WISDM v2.0 (`WISDM-P`)** | CC BY 4.0 | Smartphone-only (6 ch @ 20 Hz); window (200 samples, stride 100) **after** disjoint **35 train / 8 val / 8 test** subject split | Train-only statistics | $(35, 12)$ | $(100, 20)$, Dirichlet $\alpha \in \{0.1, 0.5\}$ |
| **Edge-IIoTset** | CC BY 4.0 | Pre-split inspection via `inspect_edge_iiot_ordering()`; if `frame.time` is absent or rows are sorted by `Attack_type`, build **15 disjoint stratified capture chunks** (2,000 flows each $\rightarrow$ **10 train / 2 val / 3 test**) | Train-only statistics | $(10, 5)$ | $(100, 20)$, Dirichlet $\alpha \in \{0.1, 0.5\}$ |

---

## 3. Pre-Flight Verification

After placing the datasets in `./data/` (or mounting them on Kaggle under `/kaggle/input/<your-dataset-slug>`), run:

```bash
# Local:
python -m heterocomp.data.inspect_datasets --config configs/base.yaml
python scripts/run_step0.py --config configs/step0_sanity.yaml

# Kaggle (set HETEROCOMP_DATA_ROOT if slug != heterocomp-fl-datasets):
export HETEROCOMP_DATA_ROOT=/kaggle/input/heterocomp-fl-datasets
python scripts/run_step0.py --config configs/kaggle.yaml
```

> **Kaggle Tip:** Run dataset inspection and split generation on a **CPU** Kaggle notebook (or locally) before switching to `GPU T4 x2` so weekly GPU hours are reserved for training sweeps.
