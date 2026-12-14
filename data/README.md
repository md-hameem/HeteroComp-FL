# Dataset Preparation & Partitioning Guide

Raw datasets are **not** committed to this repository. Download the three public **CC BY 4.0** datasets below into `./data/` before running Step 0 or full experiments.

---

## 1. Directory Layout

```text
data/
├── uci_har/          # UCI HAR (561 features, CNN1DTwoBlock d=22,302, w_idx=15)
├── wisdm/            # WISDM v2.0 (UCI ID 507; Watch watch/accel+gyro, 8 ch @ 20 Hz, CNN1DNoMeanStats d=24,534, w_idx=15)
└── edge_iiot/        # Edge-IIoTset Cyber Security Dataset (F5 leak-free, 46 exact features, EdgeIIoTMLP d=15,247, w_idx=14)
```

---

## 2. Dataset Specifications & Leakage-Free Rules

| Dataset | License | Split Rule & Leak Guards | Normalization | Model ($d$, $w_{\text{idx}}$) | Track A ($N_{\text{train}}, K$) | Track B ($N_{\text{train}}, K$) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **UCI-HAR** | CC BY 4.0 | Subject-disjoint: **21 train / 4 val / 5 test** (`30` subjects, `6` classes) | Train-only statistics | `CNN1DTwoBlock` (`22,302`, `15`) | $(21, 7)$ | $(100, 20)$, synthetic Dirichlet $\alpha \in \{0.1, 0.5\}$ |
| **WISDM v2.0 (`WISDM-W`)** | CC BY 4.0 | Watch (`watch/accel`+`gyro`), uniform **20 Hz** (`50 ms`), per-window centered accel + `[||a_c||_2, ||g||_2]` (**8 ch**, `18` classes), window `200` / stride `100` **after** **35 / 8 / 8** subject-disjoint split | Train-only statistics | `CNN1DNoMeanStats` (`24,534`, `15`) | $(35, 12)$ | $(100, 20)$, synthetic Dirichlet $\alpha \in \{0.1, 0.5\}$ |
| **Edge-IIoTset** *(Leak-Free `F5`, arXiv:2608.15761)* | CC BY 4.0 | Exact **`46`** features (`17` leaky/label cols dropped); **placeholder canonicalization** before encoding (`7 -> 0` mixed `'0'`/`'0.0'` cols; `dns.qry.name.len` `0.9999 -> 0.7233`, `mqtt.*` `1.0000 -> 0.3330`); **exact-row dedup** (`2,219,201 -> 1,885,728` unique rows, `333,473` removed, `0` cross-split dupes); `10 / 2 / 3` **contiguous capture blocks** (`15` classes) | Train-only statistics | `EdgeIIoTMLP` (`15,247`, `14`) | $(10, 5)$ | $(100, 20)$, synthetic Dirichlet $\alpha \in \{0.1, 0.5\}$ |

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
