## Summary
<!-- Briefly describe what this PR changes and which Track (1: Systems/FL, 2: Compression/Baselines, 3: Data/Eval/Paper) it belongs to. -->

## Spec v3.0 Checklist
- [ ] `configs/base.yaml` was **not** modified (or change has 2/3 team sign-off).
- [ ] No raw datasets, splits, `runs/`, or `checkpoints/` artifacts are committed.
- [ ] All models stay $\le 25,000$ parameters.
- [ ] `sim_*` (IoT simulation) and `host_*` (wall-clock execution) metrics remain strictly separated.
- [ ] Right-censoring rules are preserved (`not reached`, no imputed targets or dropped seeds).
- [ ] Unit tests and linter pass locally (`pytest` / `python -m unittest discover -s tests` and `ruff check`).
