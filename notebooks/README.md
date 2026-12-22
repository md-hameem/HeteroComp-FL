# Notebooks

- [`kaggle_p2_evidence.ipynb`](kaggle_p2_evidence.ipynb): Official Protocol v7 P2 dual-T4 runner (`configs/p2_evidence.yaml`, supports `BLOCK` in `{"prep_val", "main", "radios", "alpha05", "rc_non_iid", "ablations", "int8_dl"}`, auto-loads committed frozen anchors and `stc_best_val_frozen.json`).
- [`kaggle_pilot_v6.ipynb`](kaggle_pilot_v6.ipynb): Pre-registered 144-job Pilot v6 Validation sweep (`configs/pilot_v6.yaml`).
- [`kaggle_bakeoff_v2.ipynb`](kaggle_bakeoff_v2.ipynb): Validation-only Bake-Off v2 (`sp_1b`, `k_cap(b)`, `0.85` CSI backoff; `stc_capped_gr` vs. `topk2_capped_gr` vs. `unified_rd_v2`, `100kbps_tight`, zero Test-split access).
- [`kaggle_bakeoff_v1.ipynb`](kaggle_bakeoff_v1.ipynb): Pre-Step-D3 `Edge-IIoTset` `F5` serialization leak audit + 8-compressor Golomb-Rice Validation bake-off.
- [`kaggle_pilot_v5.ipynb`](kaggle_pilot_v5.ipynb): Fast 1-seed Kill-Gate Pilot v5 (`configs/pilot_v5.yaml`, tight deadlines across Track A & Track B).
- [`kaggle_wisdm_diagnostic.ipynb`](kaggle_wisdm_diagnostic.ipynb): Fast WISDM-P/W 4-variant + Edge-IIoTset schema/per-class F1 diagnostic.
- [`kaggle_runner.ipynb`](kaggle_runner.ipynb): Official Kaggle `GPU T4 x2` multi-seed reproducibility and visual analysis notebook (`configs/kaggle.yaml`).
  - Auto-detects mounted `/kaggle/input` datasets and downloads public `UCI-HAR` / `WISDM-P` when absent
  - Runs `pytest`, Step 0 model/parameter audits, and 50-round FedAvg sanity checks
  - Displays inline non-IID client class-distribution heatmaps, right-censored summary DataFrames, Spec v3.0 pilot-gate audits, convergence & byte-tradeoff plots (Fig. 3 style), and deadline-miss / $(k_i, b_i)$ bit-width selection charts (Fig. 4 style)
  - Executes dual-T4 sharded sweeps (`--shard-index 0/1 --num-shards 2`) with `11.5h` guard and `summary.json` auto-resume

See [`docs/KAGGLE_GUIDE.md`](../docs/KAGGLE_GUIDE.md) for the complete Kaggle execution and quota guide, and [`docs/RESEARCH_LOG.md`](../docs/RESEARCH_LOG.md) for consolidated findings.

## Executed Notebook Archive
- [`archive/bakeoff_v2_executed.ipynb`](archive/bakeoff_v2_executed.ipynb): Executed Validation Bake-Off v2 notebook (`35` runs, `0.00%` misses `35/35`, archived in `experiments/BAKEOFF_V2_REPORT.md`).
- [`archive/bakeoff_v1_executed.ipynb`](archive/bakeoff_v1_executed.ipynb): Executed `F5` Leak Audit & Validation Bake-Off v1 notebook (`65` runs, archived in `experiments/BAKEOFF_V1_REPORT.md` & `experiments/edge_leak_audit.json`).
- [`archive/pilot_seed13_executed.ipynb`](archive/pilot_seed13_executed.ipynb): Executed Kaggle Pilot v1 notebook (`track_a`, `seed=13`, pre-Step B baseline/controller diagnostics).
- [`archive/pilot_v2_seed13_executed.ipynb`](archive/pilot_v2_seed13_executed.ipynb): Executed Kaggle Pilot v2 notebook (`track_a`, `seed=13`, post-Step B with inline 9 figures and telemetry tables).
- [`archive/pilot_v3_seed13_executed.ipynb`](archive/pilot_v3_seed13_executed.ipynb): Executed Kaggle Pilot v3 notebook (`track_a`, `seed=13`, `500kbps` + `100kbps`, post-Step C with 15 inline figures and 48-run right-censored tables).
- [`archive/pilot_v4_seed13_executed.ipynb`](archive/pilot_v4_seed13_executed.ipynb): Executed Kaggle Pilot v4 notebook (`track_a`, `seed=13`, `500kbps` + `100kbps`, post-Step D-Prep with 15 inline figures, `0.933 ms` `Edge-IIoTset` controller, and `#1` `WISDM-P` accuracy).
- [`archive/step_d_track_a_executed.ipynb`](archive/step_d_track_a_executed.ipynb): Executed Kaggle Step D Track A notebook (`5` seeds `[13, 29, 47, 71, 101]` × `11` methods + `4` ablations = `450` runs + `3` Step 0 runs, `35.95 MB` output archive, `15` 5-seed figures).
