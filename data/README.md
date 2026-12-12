# Dataset Preparation & Partitioning Guide

Raw datasets are **not** committed to this repository. Download the three public **CC BY 4.0** datasets below into `./data/` before running Step 0 or full experiments.

---

## 1. Directory Layout

```text
data/
├── uci_har/          # UCI Human Activity Recognition Using Smartphones (561 features)
├── wisdm/            # WISDM Smartwatch & Smartphone Activity & Biometrics (UCI ID 507; Step D2 uses watch/accel & watch/gyro)
└── edge_iiot/        # Edge-IIoTset Cyber Security Dataset (46 exact features after dropping 17 leaky/label cols)
```

---

## 2. Dataset Specifications & Leakage-Free Rules

| Dataset | License | Split Rule | Normalization | Track A ($N_{\text{train}}, K$) | Track B ($N_{\text{train}}, K$) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **UCI-HAR** | CC BY 4.0 | Disjoint subject-wise: **21 train / 4 val / 5 test** (30 total) | Train-only statistics | $(21, 7)$ | $(100, 20)$, Dirichlet $\alpha \in \{0.1, 0.5\}$ |
| **WISDM v2.0 (`WISDM-W`)** | CC BY 4.0 | Smartwatch-only (`watch/accel` + `watch/gyro`), uniform **20 Hz** (`50 ms`) resampling, per-window mean-centered accel + `[||a_c||_2, ||g||_2]` (**8 ch**), window 200 / stride 100 **after** disjoint **35 train / 8 val / 8 test** subject split | Train-only statistics | $(35, 12)$ | $(100, 20)$, Dirichlet $\alpha \in \{0.1, 0.5\}$ |
| **Edge-IIoTset** | CC BY 4.0 | Pre-split inspection via `inspect_edge_iiot_ordering()`; exact **46** numeric features (17 leaky/timestamp/label cols dropped); **15 disjoint stratified chunks** (`20,000` flows each = `300,000` total $\rightarrow$ **10 train / 2 val / 3 test**) | Train-only statistics | $(10, 5)$ | $(100, 20)$, Dirichlet $\alpha \in \{0.1, 0.5\}$ |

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
