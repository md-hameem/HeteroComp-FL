# Ablation Configs

All ablation overrides must inherit from `../base.yaml` (`extends: ../base.yaml`) and modify **only** the targeted ablation keys listed in Section 8 of `docs/specs/heterocomp-fl-blueprint-v3.0.md` and Section 5 of `docs/LITERATURE_EVIDENCE_REVIEW.md`:

- `no_ef` ([`no_ef.yaml`](no_ef.yaml)): disable error feedback ($e_i = 0$) — validates EF necessity noted in `TEASQ-Fed` / `FedAdaptQ`
- `fixed_vs_adaptive` ([`greedy_mse.yaml`](greedy_mse.yaml)): greedy minimum-MSE (`sufficient_contraction_delta: null`) vs. sufficient-contraction joint `(k_i, b_i)` (`0.85`), plus **`topk4_ef`** (`Top-k + fixed 4-bit + EF` `G001` decisive falsification baseline)
- `snr_threshold` ([`snr_threshold.yaml`](snr_threshold.yaml)): `compression.use_snr_threshold: true`
- `staleness_decay` ([`no_staleness_decay.yaml`](no_staleness_decay.yaml)): `compression.residual_staleness_decay: 1.0` vs. `0.9`
- `index_vs_bitmask`: force naive 32-bit index-list vs. `min_index_list_or_bitmask` (`G002` evaluation)
- `dropout_stress`: 10% / 30% forced channel dropout
- `dirichlet_skew`: `alpha = 0.1` vs. `0.5`
- `fedsparq_addons`: enable FedProx + server momentum on **both** FedSparQ and HeteroComp-FL (testing `FedAvgM` vs. `STC` small-batch non-IID sensitivity)

Never modify `configs/base.yaml` for an ablation run.
