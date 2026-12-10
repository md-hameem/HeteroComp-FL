# Ablation Configs

All ablation overrides must inherit from `../base.yaml` (`extends: ../base.yaml`) and modify **only** the targeted ablation keys listed in Section 8 of `docs/specs/heterocomp-fl-blueprint-v3.0.md` and Section 5 of `docs/LITERATURE_EVIDENCE_REVIEW.md`:

- `no_ef`: disable error feedback ($e_i = 0$) — validates EF necessity noted in `TEASQ-Fed` / `FedAdaptQ`
- `fixed_vs_adaptive`: fixed `(k, b)` and **`Top-k + fixed 4-bit + EF`** (`G001` decisive falsification ablation) vs. joint empirical-MSE `(k_i, b_i)`
- `snr_threshold`: `compression.use_snr_threshold: true`
- `staleness_decay`: `compression.residual_staleness_decay: 1.0` vs. `0.9`
- `index_vs_bitmask`: force naive 32-bit index-list vs. `min_index_list_or_bitmask` (`G002` evaluation)
- `dropout_stress`: 10% / 30% forced channel dropout
- `dirichlet_skew`: `alpha = 0.1` vs. `0.5`
- `fedsparq_addons`: enable FedProx + server momentum on **both** FedSparQ and HeteroComp-FL (testing `FedAvgM` vs. `STC` small-batch non-IID sensitivity)

Never modify `configs/base.yaml` for an ablation run.
