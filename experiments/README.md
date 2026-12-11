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
1. **Primary `G001` Falsification Test:** Evaluate **HeteroComp-FL** against `FedSparQ` (with/without FedProx), `FedAdaptQ` (UCI-HAR), `FL-CATE` (*IEEE IoT-J* 2025), `adaMC` (*IEEE IoT-J* 2025), and `Top-k + fixed 4-bit + EF` under matched hard $(T_{\max}, E_{\max,i})$ and matched average uploaded bytes ($\pm 2\%$) across `UCI-HAR`, `WISDM-P`, and `Edge-IIoTset` (Track A + Track B $N=100, \alpha=0.1$).
   - *Falsification criterion:* If `Top-k + fixed 4-bit + EF` or byte-matched `FedSparQ` matches or beats HeteroComp-FL in bytes-to-target and deadline-miss rate on $\ge 2$ of 3 datasets, the joint $(k_i, b_i)$ claim is undermined and must be reported honestly.
2. **Provisional `G002` Index-Encoding Ablation:** Quantify deadline-miss rate improvement from exact $\min(\lceil\log_2 d\rceil k, d)$ wire-bit accounting vs. naive 32-bit index lists.

## Kaggle Dual-T4 Execution & Auto-Resume
For cloud sweeps on Kaggle (`GPU T4 x2`, 4 vCPUs, 12h commit cap), use [`configs/kaggle.yaml`](../configs/kaggle.yaml) and [`scripts/run_kaggle_sweep.py`](../scripts/run_kaggle_sweep.py):
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_kaggle_sweep.py --config configs/kaggle.yaml --shard-index 0 --num-shards 2 &
CUDA_VISIBLE_DEVICES=1 python scripts/run_kaggle_sweep.py --config configs/kaggle.yaml --shard-index 1 --num-shards 2 &
wait
```
Completed runs with a valid `summary.json` are skipped automatically on restart (`auto_resume: true`), and `TimeBudgetGuard` stops launching new jobs at `11.5h` so `/kaggle/working/runs` is preserved cleanly. See [`docs/KAGGLE_GUIDE.md`](../docs/KAGGLE_GUIDE.md).
