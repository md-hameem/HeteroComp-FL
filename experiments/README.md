# Experiments Runbook (Spec v3.0 & Literature Evidence Protocol)

## Logging & Directory Conventions

Every run writes to `runs/<track>/<dataset>/<method>/seed_<seed>/` (gitignored) and must produce:
- `config_resolved.yaml`: exact merged config + git commit hash
- `round_metrics.jsonl`: per-round metrics with separate `sim_*` and `host_*` fields
- `client_metrics.jsonl`: per-client compression choices `(k_i, b_i)`, `reason_code`, `sim_energy_j`, `sim_tx_bytes`
- `summary.json`: `reached_target`, `censored_at_round`, `censored_at_bytes`, `best_score`, `gap_to_target`

## Right-Censoring Rule
Never drop a seed or extrapolate a missing curve. If a run fails to achieve two consecutive EMA ($\rho=0.7$) evaluations $\ge \tau_{d,\alpha}$ within 200 rounds:
- Set `reached_target: false`
- Report `"not reached"` in paper tables alongside median/IQR and censoring rate.

## Decisive Falsification Experiments (`G001` & `G002`)
Per Section 5.1 of [`docs/LITERATURE_EVIDENCE_REVIEW.md`](../docs/LITERATURE_EVIDENCE_REVIEW.md):
1. **Primary `G001` Falsification Test:** Evaluate **HeteroComp-FL** against `FedSparQ`, `FedAdaptQ`, `FL-CATE` (*IEEE IoT-J* 2025), `adaMC` (*IEEE IoT-J* 2025), `topk4_fixed` (`25%` + 4-bit + EF, unconstrained), and `topk4_capped` ($\min(0.25d, k_i^{\max}(4))$ + 4-bit + EF) under matched hard $(T_{\max}, E_{\max,i})$ constraints across `UCI-HAR`, `WISDM-W`, and `Edge-IIoTset` (Track A + Track B $N=100, \alpha \in \{0.1, 0.5\}$).
   - *Falsification criterion:* If `topk4_fixed`, `topk4_capped`, or `FL-CATE`/`FedAdaptQ` matches or beats HeteroComp-FL in `bytes_to_target` and deadline-miss rate on $\ge 2$ of 3 datasets, the joint $(k_i, b_i)$ claim is undermined and must be reported honestly.
2. **Provisional `G002` Index-Encoding Ablation:** Quantify deadline-miss rate improvement from exact $\min(\lceil\log_2 d\rceil k, d)$ wire-bit accounting vs. naive 32-bit index lists.

## Kaggle Dual-T4 Execution & Auto-Resume
For cloud sweeps on Kaggle (`GPU T4 x2`, 4 vCPUs, 12h commit cap), use [`configs/kaggle.yaml`](../configs/kaggle.yaml) and [`scripts/run_kaggle_sweep.py`](../scripts/run_kaggle_sweep.py):
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_kaggle_sweep.py --config configs/kaggle.yaml --shard-index 0 --num-shards 2 &
CUDA_VISIBLE_DEVICES=1 python scripts/run_kaggle_sweep.py --config configs/kaggle.yaml --shard-index 1 --num-shards 2 &
wait
```
Completed runs with a valid `summary.json` are skipped automatically on restart (`auto_resume: true`), and `TimeBudgetGuard` stops launching new jobs at `11.5h` so `/kaggle/working/runs` is preserved cleanly. See [`docs/KAGGLE_GUIDE.md`](../docs/KAGGLE_GUIDE.md).

## Protocol v7 P2 Evidence Archive (`804 / 804` Runs Complete)

- **Unified Master Summary:** [`P2_MASTER_SUMMARY.md`](P2_MASTER_SUMMARY.md) & [`p2_master_summary.json`](p2_master_summary.json) (built by [`scripts/build_p2_master_summary.py`](../scripts/build_p2_master_summary.py); includes primary `n=5` seed-block clustered Holm-Bonferroni inference)
- **Pre-Test Frozen `prep_val` Artifacts (`132` Val-only runs):** [`stc_best_val_frozen.json`](stc_best_val_frozen.json), [`p2_val_anchors.json`](p2_val_anchors.json), [`p2_centralized_val_ref.json`](p2_centralized_val_ref.json)
- **Block Reports (`633` Test runs):**
  - `main` (`240`): [`P2_MAIN_REPORT.md`](P2_MAIN_REPORT.md) / [`p2_main_report.json`](p2_main_report.json)
  - `radios` (`150`): [`P2_RADIOS_REPORT.md`](P2_RADIOS_REPORT.md) / [`p2_radios_report.json`](p2_radios_report.json)
  - `alpha05` (`120`): [`P2_ALPHA05_REPORT.md`](P2_ALPHA05_REPORT.md) / [`p2_alpha05_report.json`](p2_alpha05_report.json)
  - `rc_non_iid` (`60`): [`P2_RC_NON_IID_REPORT.md`](P2_RC_NON_IID_REPORT.md) / [`p2_rc_non_iid_report.json`](p2_rc_non_iid_report.json)
  - `ablations` (`45`): [`P2_ABLATIONS_REPORT.md`](P2_ABLATIONS_REPORT.md) / [`p2_ablations_report.json`](p2_ablations_report.json)
  - `int8_dl` (`18`): [`P2_INT8_DL_REPORT.md`](P2_INT8_DL_REPORT.md) / [`p2_int8_dl_report.json`](p2_int8_dl_report.json)
- **Audit Controls & Zero-Training Wire Audits (`39` control runs):**
  - `stc_capped_gr_02_screened` (`30`): [`P2_STC02_SCREENED_REPORT.md`](P2_STC02_SCREENED_REPORT.md) / [`p2_stc02_screened_report.json`](p2_stc02_screened_report.json)
  - Fixed `heterocomp_clipped_2b` (`9`): [`P2_CLIPPED_2B_REPORT.md`](P2_CLIPPED_2B_REPORT.md) / [`p2_clipped_2b_report.json`](p2_clipped_2b_report.json)
  - Snapshot replay (`unclipped` vs `q99.9` clipped `2-bit`): [`CLIPPED_2B_SNAPSHOT.md`](CLIPPED_2B_SNAPSHOT.md) / [`CLIPPED_2B_SNAPSHOT.json`](CLIPPED_2B_SNAPSHOT.json)
  - Exact Golomb-Rice & `HCP3` framing audit: [`WIRE_OVERHEAD_REPORT.md`](WIRE_OVERHEAD_REPORT.md) / [`WIRE_OVERHEAD_REPORT.json`](WIRE_OVERHEAD_REPORT.json)
- **Preflight Audit:** [`PROTOCOL_V7_PREFLIGHT_AUDIT.md`](PROTOCOL_V7_PREFLIGHT_AUDIT.md)

## Stage P1 Golden Fixtures & Stage P3 ESP32-S3 Host-Loopback HIL Log

- **Stage P1 C11 golden fixtures:** [`tests/golden/`](../tests/golden/) (deterministic vectors/fixtures from [`scripts/export_golden_vectors.py`](../scripts/export_golden_vectors.py)) — verified `15/15` bit-exact codec/wire, `4/4` malformed frames rejected, `2/2` MLP single-step parity within `rtol=1e-5, atol=1e-6`; build flags, arena contract, and error tables in [`csrc/README.md`](../csrc/README.md).
- **Stage P3 20-round TCP HIL host-loopback log:** [`esp32s3_hil_log.json`](esp32s3_hil_log.json) (`schema: esp32s3_hil_log_v1`, `stage: P3`, `dataset: uci_har`, 20 rounds, `99` simulator clients, injected NACK rounds `5,12`, replay round `9`, bad-CRC reject round `3`, `17` physical-client ACK commits, `3` decay rounds).
  - **Honest hardware scope:** the log records `client_kind: "host_loopback_c11_core"` and `physical_hardware_verified: false` — it exercises the host C11 loopback client linked against the same portable `bench_core.c` + `csrc/src/*.c` core as the firmware over `127.0.0.1`, **not** physical silicon. ESP-IDF **v5.2.2** compile-only builds succeed for both ESP32-S3 (`firmware/esp32s3/README.md`) and the ESP32-C3 INA226 logger (`firmware/esp32c3_ina226/README.md`); physical flash/on-board benchmarking on `ESP32-S3-DevKitC-1 N8R8` / ESP32-C3 remains pending.
- **ESP32-C3 INA226 power logger (pre-hardware, compile-only):** [`firmware/esp32c3_ina226/`](../firmware/esp32c3_ina226/) — I2C probe/calibration and JSON-line bus voltage, shunt voltage, current/power, and trapezoidal mJ integration; ESP-IDF v5.2.2 build verified (`0x2d220` B image), no board flashed or measured (`physical_hardware_verified: false`).

## Pilot & Step D Results Archive
- **Validation Bake-Off v2 (`seed=13`, `120` rounds, `100kbps_tight`, Validation-only):** [`BAKEOFF_V2_REPORT.md`](BAKEOFF_V2_REPORT.md) & [`notebooks/archive/bakeoff_v2_executed.ipynb`](../notebooks/archive/bakeoff_v2_executed.ipynb) — `35` runs testing `UnifiedRDv2` (`sp_1b`, `k_cap(b)`, `0.85` CSI backoff) vs. `stc_capped_gr` and `topk2_capped_gr`: **`0.00%` misses across `35/35` runs**, `stc_capped_gr` failed both `WISDM-W` regimes (`4/6`) and violated `delta_min` (`4/6`), while `unified_rd_v2_lam10` reached `6/6` and beat `topk2_capped_gr` on `6/6` (`-8.8%` to `-82.7%` `b2t`, `-33.3%` to `-70.7%` Total KB, `-18.3%` to `-36.7%` mean TX energy).
- **Validation Bake-Off v1 (`seed=13`, `120` rounds, `100kbps_tight`, Validation-only, Commits `83bf58c`/`ff08dd0`):** [`BAKEOFF_V1_REPORT.md`](BAKEOFF_V1_REPORT.md), [`edge_leak_audit.json`](edge_leak_audit.json), & [`notebooks/archive/bakeoff_v1_executed.ipynb`](../notebooks/archive/bakeoff_v1_executed.ipynb) — verified `F5` `Edge-IIoTset` leak fix (`333,473` dupes removed, `7 -> 0` mixed zero cols, `dns.qry.name.len` `0.9999 -> 0.7233`, `PASS`), `stc_golomb_ef` winning `bytes_to_target` (`6/6`), `topk2_capped_gr` hitting `0.00%` misses (`6/6`), and `Energy-Bind = 0.0%` (`F3`).
- **Chronological Research Log & Figures:** [`docs/RESEARCH_LOG.md`](../docs/RESEARCH_LOG.md) (with archived 5-seed `track_a` figures stored in [`docs/figures/`](../docs/figures/)).
- **Kill-Gate Pilot v5 (`seed=13`, `150` rounds, `Spec v3.1`, tight deadlines, Commit `6e5fa49`):** `68` runs (`4` Stage A `lambda_rd` calibration + `48` Stage B Track A on `100kbps_tight`/`500kbps_tight` + `16` Stage C Track B `alpha=0.1` on `UCI-HAR`/`WISDM-W`) verified `WISDM-W` (`0.7350–0.7468`), `Edge-IIoTset` `46`-feature `20k`-chunk (`0.5780–0.5792` Macro-F1), Lagrangian `rate_distortion` (`0.00%–0.06%` misses), and `Track B` `60.3%` byte advantage (`5,389.6 KB` vs. `13,585.5 KB` `topk4_capped`), while identifying the 4 Step D3 fixes ahead of Pilot v6.
- **Kaggle Data & Model Diagnostic (`seed=13`, Commit `e4f3db1`):** [`notebooks/kaggle_wisdm_diagnostic.ipynb`](../notebooks/kaggle_wisdm_diagnostic.ipynb) & [`scripts/run_data_diagnostic.py`](../scripts/run_data_diagnostic.py) — proved pocket phone orientation (`WISDM-P` `0.251`) vs. dominant wrist (`WISDM-W` `0.7515`) + `Edge-IIoTset` `46`-feature zero-padding and tiny `2,000`-row chunks (`3–4` minority flows).
- **Archived Pre-Step-D2 Step D Track A (`11` Methods + `4` Ablations = `450` Runs, Commit `b9c8de2`):** [`STEP_D_TRACK_A_REPORT.md`](STEP_D_TRACK_A_REPORT.md), [`step_d_track_a_summary.csv`](step_d_track_a_summary.csv), & [`step_d_track_a_ablations.csv`](step_d_track_a_ablations.csv) — pre-Step-D2 archived sweep (`0.04%–0.31%` misses, `66.10%–86.00%` Total-KB reduction and `82.92%–93.15%` censored `bytes_to_target` reduction vs. `FedAvg`), superseded after forensic audit caught `topk4_ef` budget clamping and `WISDM-P`/`Edge-IIoTset` issues.
- **Pilot v1 (Seed 13, `track_a`, `500kbps`, 200 rounds):** [`PILOT_SEED13_REPORT.md`](PILOT_SEED13_REPORT.md) — exposed `SCAFFOLD` control-variate divergence, `adamc` byte/momentum bugs, and `WISDM-P` client-learning stall.
- **Pilot v2 (Seed 13, `track_a`, `500kbps`, after Step B fixes):** [`PILOT_V2_SEED13_REPORT.md`](PILOT_V2_SEED13_REPORT.md) & [`pilot_v2_seed13_summary.csv`](pilot_v2_seed13_summary.csv) — verified `0.00%` deadline misses, `0.779–0.858 ms` controller latency, fixed `SCAFFOLD`/`adamc`, and diagnosed the mid-riser quantizer root cause (`2-bit` MSE `10.131` vs. zero-centered `0.613`).
- **Pilot v3 (Seed 13, `track_a`, `500kbps` & `100kbps`, after Step C fixes):** [`PILOT_V3_SEED13_REPORT.md`](PILOT_V3_SEED13_REPORT.md) & [`pilot_v3_seed13_summary.csv`](pilot_v3_seed13_summary.csv) — verified **#1 lowest total bytes on all 6 `(dataset, radio)` runs** (`-61%` to `-70%` vs Pilot v2), `0.00%–0.21%` misses, dynamic `{2, 4, 8}`-bit + Top-k adaptation, `+13.1 pp` `UCI-HAR` Val EMA (`0.9314`), and `3.5×` faster `QSGD`.
- **Pilot v4 (Seed 13, `track_a`, `500kbps` & `100kbps`, after Step D-Prep):** [`PILOT_V4_SEED13_REPORT.md`](PILOT_V4_SEED13_REPORT.md) & [`pilot_v4_seed13_summary.csv`](pilot_v4_seed13_summary.csv) — verified `< 1.0 ms` Kaggle controller `PASS` on `Edge-IIoTset` (`0.933–0.940 ms`), **`#1` `WISDM-P` test accuracy on both radios (`0.2945` / `0.2632`)**, **`#1` lowest uploaded bytes on all 6/6 runs**, and crisp `fig4` titles.
