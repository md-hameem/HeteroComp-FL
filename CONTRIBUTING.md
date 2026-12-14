# Contributing to HeteroComp-FL (4-Author Team Rules)

Maintainers (Exact Paper Order, All 4 ORCIDs Verified `[DONE]`):
1. **Mohammad Hamim** ([`0000-0002-2503-4202`](https://orcid.org/0000-0002-2503-4202), `3820261041@bit.edu.cn`, `@md-hameem`) — *School of Computer Science and Technology, Beijing Institute of Technology, Beijing, China*
2. **Nurul Hakim Asif** ([`0009-0000-8415-0716`](https://orcid.org/0009-0000-8415-0716), `3820261038@bit.edu.cn`, `@Aatist`) — *School of Computer Science and Technology, Beijing Institute of Technology, Beijing, China*
3. **Bishal Poudel** ([`0009-0008-5169-9604`](https://orcid.org/0009-0008-5169-9604), `bishalpoudel607@gmail.com`, `@theanxiuser`) — *School of Cyberspace Science and Technology, Beijing Institute of Technology, Beijing, China*
4. **Vaskar Biswas** ([`0009-0007-7881-5663`](https://orcid.org/0009-0007-7881-5663), `vaskarstudy@gmail.com`, `@Vaskar71`) — *School of Computer Science and Technology, Beijing Institute of Technology, Beijing, China*

This repository follows **Spec v3.0+ Hardened** (`PROJECT_HANDBOOK.md` and `docs/TEAM_WORKFLOW.md`). All four co-authors share `src/heterocomp/types.py` and `configs/base.yaml` as strict contracts so work proceeds in parallel with minimal merge conflicts.

## 1. Ownership & Branching

| Track | Owner | Owned Directories & Scope | Branch Prefix |
| :--- | :--- | :--- | :--- |
| **Track 1 — Systems, Runtime & Edge HW** | **Mohammad Hamim** (`@md-hameem`) | `src/heterocomp/systems/`, `src/heterocomp/fl/`, `src/heterocomp/runtime/`, `scripts/profile_sbc.py` (Pi Zero 2 W), Kaggle T4 x2 | `feat/sys-*` |
| **Track 2 — Compression & Theory** | **Bishal Poudel** (`@theanxiuser`) | `src/heterocomp/compression/`, `src/heterocomp/baselines/`, Proposition 1 & `Fed-EF` theory | `feat/algo-*` |
| **Track 3 — Data, Models & Evaluation** | **Vaskar Biswas** (`@Vaskar71`) | `src/heterocomp/data/`, `src/heterocomp/models/`, `src/heterocomp/eval/`, censored metrics & `rc-non-iid` | `feat/exp-*` |
| **Track 4 — Manuscript, Figures & Audit** | **Nurul Hakim Asif** (`@Aatist`) | `paper/` (`<= 8` pp *IEEE IoT-J* Single-Blind, `$0` APC Traditional, `$175`/page >8 pp, PSPB AI disclosure), `docs/`, `experiments/` | `feat/paper-*` |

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
