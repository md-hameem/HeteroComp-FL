# Notebooks

- [`kaggle_runner.ipynb`](kaggle_runner.ipynb): Official Kaggle `GPU T4 x2` reproducibility and visual analysis notebook aligned with Spec v3.0 and `G001`/`G003`:
  - Auto-detects mounted `/kaggle/input` datasets and downloads public `UCI-HAR` / `WISDM-P` when absent
  - Runs `pytest`, Step 0 model/parameter audits, and 50-round FedAvg sanity checks
  - Displays inline non-IID client class-distribution heatmaps, right-censored summary DataFrames, Spec v3.0 pilot-gate audits, convergence & byte-tradeoff plots (Fig. 3 style), and deadline-miss / $(k_i, b_i)$ bit-width selection charts (Fig. 4 style)
  - Executes dual-T4 sharded sweeps (`--shard-index 0/1 --num-shards 2`) with `11.5h` guard and `summary.json` auto-resume

See [`docs/KAGGLE_GUIDE.md`](../docs/KAGGLE_GUIDE.md) for the complete Kaggle execution and quota guide, and [`docs/RESEARCH_LOG.md`](../docs/RESEARCH_LOG.md) for consolidated findings.

## Executed Notebook Archive
- [`archive/pilot_seed13_executed.ipynb`](archive/pilot_seed13_executed.ipynb): Executed Kaggle Pilot v1 notebook (`track_a`, `seed=13`, pre-Step B baseline/controller diagnostics).
- [`archive/pilot_v2_seed13_executed.ipynb`](archive/pilot_v2_seed13_executed.ipynb): Executed Kaggle Pilot v2 notebook (`track_a`, `seed=13`, post-Step B with inline 9 figures and telemetry tables).
- [`archive/pilot_v3_seed13_executed.ipynb`](archive/pilot_v3_seed13_executed.ipynb): Executed Kaggle Pilot v3 notebook (`track_a`, `seed=13`, `500kbps` + `100kbps`, post-Step C with 15 inline figures and 48-run right-censored tables).
- [`archive/pilot_v4_seed13_executed.ipynb`](archive/pilot_v4_seed13_executed.ipynb): Executed Kaggle Pilot v4 notebook (`track_a`, `seed=13`, `500kbps` + `100kbps`, post-Step D-Prep with 15 inline figures, `0.933 ms` `Edge-IIoTset` controller, and `#1` `WISDM-P` accuracy).
- [`archive/step_d_track_a_executed.ipynb`](archive/step_d_track_a_executed.ipynb): Executed Kaggle Step D Track A notebook (`5` seeds `[13, 29, 47, 71, 101]` × `11` methods + `4` ablations = `450` runs + `3` Step 0 runs, `35.95 MB` output archive, `15` 5-seed figures).
