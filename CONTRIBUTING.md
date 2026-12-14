# Contributing to HeteroComp-FL (4-Author Team Rules)

Maintainers: Mohammad Hamim (`@md-hameem`), Nurul Hakim Asif (`@Aatist`), Bishal Poudel (`@theanxiuser`), Vaskar Biswas (`@Vaskar71`). This repository follows **Spec v3.0/v3.2** (`docs/specs/heterocomp-fl-blueprint-v3.0.md` and `PROJECT_HANDBOOK.md`). All four co-authors share `src/heterocomp/types.py` and `configs/base.yaml` as strict contracts so work proceeds in parallel with minimal merge conflicts.

## 1. Ownership & Branching

| Track | Primary Owners / Role | Owned Directories | Branch Prefix |
| :--- | :--- | :--- | :--- |
| **Track 1** | Systems, Radio & Flower Runtime | `src/heterocomp/systems/`, `src/heterocomp/fl/`, `scripts/profile_sbc.py` | `feat/sys-*` |
| **Track 2** | Compression, Theory & Baselines | `src/heterocomp/compression/`, `src/heterocomp/baselines/` | `feat/algo-*` |
| **Track 3** | Data, Models, Eval & Manuscript | `src/heterocomp/data/`, `src/heterocomp/models/`, `src/heterocomp/eval/`, `paper/` | `feat/exp-*` |
| **Track 4** | Physical Edge Profiling, Proofs & Paper Figs | `scripts/profile_sbc.py`, `paper/`, `docs/figures/`, `notebooks/` | `feat/paper-*` |

- **Shared Files (`configs/base.yaml`, `src/heterocomp/types.py`, `src/heterocomp/config.py`):** Require approval from **at least 2 of 4** team members before merging.
- **Branch naming:** `<type>/<track>-<short-topic>` (e.g., `feat/algo-empirical-mse`, `fix/sys-energy-cap`, `docs/exp-table3`).
- **Keep PRs small (<400 diff lines)** and focused on one track.

## 2. Pre-PR Verification Checklist

Before opening a Pull Request, run:
```bash
ruff check src tests scripts
mypy src
pytest -q
```
*(Or `python -m unittest discover -s tests` if `pytest` is not yet installed.)*

Every PR must confirm:
1. **No raw datasets, splits, checkpoints, or `runs/` logs committed** (stay inside gitignored directories).
2. **`configs/base.yaml` untouched** unless explicitly updating the frozen spec by team consensus.
3. **Parameter budget respected:** All models in `src/heterocomp/models/` remain $\le 25,000$ parameters.
4. **Metric integrity:** Simulated IoT metrics use `sim_*` prefixes; host runtime metrics use `host_*` prefixes.
5. **Right-censoring honored:** Never drop failed seeds or impute missed targets.

## 3. Commit Message Convention

Use conventional prefixes:
- `feat(compression): ...`
- `fix(systems): ...`
- `exp(edge-iiot): ...`
- `paper(results): ...`
- `test(budget): ...`
