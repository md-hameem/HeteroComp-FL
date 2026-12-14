# Running HeteroComp-FL on Kaggle (`GPU T4 x2`)

This guide covers end-to-end execution of **HeteroComp-FL (Spec v3.0)** on Kaggle's free **GPU T4 x2** notebooks (2 × 16 GB VRAM, 4 vCPU cores, ~29–30 GB RAM, 20 GB persistent `/kaggle/working`, 12-hour session limit, ~30h/week GPU quota).

> **Important:** Kaggle handles all simulation sweeps, baselines, and ablations. The physical edge SBC latency/memory benchmark (`scripts/profile_sbc.py`) must still be run once on an actual edge device (Raspberry Pi Zero 2 W or Jetson).

---

## 1. Prepare Datasets Without Wasting GPU Quota

1. **Phone-verify your Kaggle account** (required to enable GPU T4 x2).
2. Download **UCI-HAR**, **WISDM v2.0**, and **Edge-IIoTset** (see [`data/README.md`](../data/README.md)) and upload them as a private Kaggle Dataset (e.g., `heterocomp-fl-datasets`) with subfolders:
   ```text
   heterocomp-fl-datasets/
   ├── uci_har/
   ├── wisdm/
   └── edge_iiot/
   ```
3. Run data inspection and split generation on a **CPU notebook** (Accelerator: `None`) or locally—never spend weekly T4 hours on CSV parsing.

---

## 2. Import & Configure Active Kaggle Notebooks

Available Kaggle notebooks in [`notebooks/`](../notebooks/):
- [`notebooks/kaggle_bakeoff_v2.ipynb`](../notebooks/kaggle_bakeoff_v2.ipynb): **Validation-only Bake-Off v2** (`sp_1b`, `k_cap(b)`, `0.85` CSI backoff; compares `stc_capped_gr` vs. `topk2_capped_gr` vs. `unified_rd_v2`, runs `scripts/run_bakeoff_v2.py`, outputs `bakeoff_v2_report.md` & `bakeoff_v2_artifacts.tar.gz`).
- [`notebooks/kaggle_bakeoff_v1.ipynb`](../notebooks/kaggle_bakeoff_v1.ipynb): **Edge-IIoTset `F5` Leak Audit & Golomb-Rice Validation Bake-Off v1** (`scripts/run_validation_bakeoff.py`, outputs `bakeoff_v1_report.md` & `bakeoff_v1_artifacts.tar.gz`).
- [`notebooks/kaggle_pilot_v5.ipynb`](../notebooks/kaggle_pilot_v5.ipynb): Fast **1-seed Kill-Gate Pilot v5** (`configs/pilot_v5.yaml`, Stages A/B/C on tight deadlines `100kbps_tight` & `500kbps_tight`, runs `scripts/run_pilot_v5.py`).
- [`notebooks/kaggle_wisdm_diagnostic.ipynb`](../notebooks/kaggle_wisdm_diagnostic.ipynb): Fast **5–8 min WISDM-P/W & Edge-IIoTset data/F1 diagnostic** (`scripts/run_data_diagnostic.py`).
- [`notebooks/kaggle_runner.ipynb`](../notebooks/kaggle_runner.ipynb): Official **multi-seed sweep template** (`configs/kaggle.yaml`).

1. In Kaggle, click **Create → New Notebook → File → Import Notebook → GitHub** and import:
   - Repo: `https://github.com/md-hameem/HeteroComp-FL`
   - Notebook path: choose `notebooks/kaggle_bakeoff_v2.ipynb`, `notebooks/kaggle_bakeoff_v1.ipynb`, `notebooks/kaggle_pilot_v5.ipynb`, `notebooks/kaggle_wisdm_diagnostic.ipynb`, or `notebooks/kaggle_runner.ipynb`.
2. In the right sidebar:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On` (required to clone the repo and install `flwr==1.45.0`)
   - **Input:** Add your `heterocomp-fl-datasets` dataset.
3. If your Kaggle dataset slug differs from `heterocomp-fl-datasets`, set `HETEROCOMP_DATA_ROOT` (no edits to `configs/base.yaml` or `configs/kaggle.yaml` needed):
   ```python
   os.environ["HETEROCOMP_DATA_ROOT"] = "/kaggle/input/<your-dataset-slug>"
   ```

---

## 3. Fast Environment Bootstrap

Kaggle already includes PyTorch, NumPy, SciPy, Pandas, Scikit-Learn, and Matplotlib. Run `scripts/kaggle_setup.py` to install **only** `flwr==1.45.0` and `heterocomp-fl` in editable mode, plus print GPU/RAM/disk diagnostics:

```bash
python scripts/kaggle_setup.py --config configs/kaggle.yaml --install-deps
python scripts/run_step0.py --config configs/kaggle.yaml
```

---

## 4. Dual-T4 Sharding, Auto-Resume & 12-Hour Safety

Kaggle T4 x2 provides **2 independent T4 GPUs** and **4 vCPUs** with a **12-hour** hard session cutoff and a **20-minute** interactive idle timeout:

- **Always use "Save & Run All (Commit)"** for multi-hour sweeps (do not leave interactive tabs idle).
- **Shard across both T4 GPUs:** Run two parallel workers pinned to `cuda:0` and `cuda:1` (keeping `max_workers <= 4`):
  ```bash
  CUDA_VISIBLE_DEVICES=0 python scripts/run_kaggle_sweep.py --config configs/kaggle.yaml --shard-index 0 --num-shards 2 &
  CUDA_VISIBLE_DEVICES=1 python scripts/run_kaggle_sweep.py --config configs/kaggle.yaml --shard-index 1 --num-shards 2 &
  wait
  ```
- **Session Budget Guard (`11.5h`):** `TimeBudgetGuard` stops launching new runs 30 minutes before Kaggle's 12-hour termination so `/kaggle/working/runs` is saved cleanly.
- **Auto-Resume:** Re-running the same commit skips any `(track, dataset, method, seed)` run that already has a valid `summary.json`. Attach the previous notebook's output as an Input dataset or copy prior `runs/` into `/kaggle/working/runs/` to continue across sessions.

---

## 5. Preserving Results Across Sessions

Before the notebook finishes, Cell 8 automatically archives `/kaggle/working/runs` and `/kaggle/working/figures` into:
```text
/kaggle/working/heterocomp_artifacts.tar.gz
```
Download `heterocomp_artifacts.tar.gz` (or `bakeoff_v2_artifacts.tar.gz` / `bakeoff_v2_report.md`, `bakeoff_v1_artifacts.tar.gz` / `bakeoff_v1_report.md`, `pilot_v5_artifacts.tar.gz` / `pilot_v5_report.md`) from the Kaggle **Output** tab and analyze/compile figures locally under gitignored `runs/`. For Bake-Off v1/v2, Pilot v5, Data Diagnostic, and archived Step D Track A findings, see [`docs/RESEARCH_LOG.md`](RESEARCH_LOG.md), [`PROJECT_HANDBOOK.md`](../PROJECT_HANDBOOK.md), [`experiments/BAKEOFF_V2_REPORT.md`](../experiments/BAKEOFF_V2_REPORT.md), [`experiments/BAKEOFF_V1_REPORT.md`](../experiments/BAKEOFF_V1_REPORT.md), and [`experiments/STEP_D_TRACK_A_REPORT.md`](../experiments/STEP_D_TRACK_A_REPORT.md).
