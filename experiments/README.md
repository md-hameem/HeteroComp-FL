# Experiments Runbook (Spec v3.0)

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
