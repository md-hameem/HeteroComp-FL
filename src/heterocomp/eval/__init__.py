"""Track 3 (Eval): Target-score EMA, right-censoring summaries, and IEEE IoT-J plotting."""

from heterocomp.eval.metrics import evaluate_target_censoring, update_ema
from heterocomp.eval.plotting import (
    check_pilot_gates,
    plot_convergence_and_bytes,
    plot_dataset_overview,
    plot_deadline_miss_and_energy,
    summarize_runs,
)

__all__ = [
    "check_pilot_gates",
    "evaluate_target_censoring",
    "plot_convergence_and_bytes",
    "plot_dataset_overview",
    "plot_deadline_miss_and_energy",
    "summarize_runs",
    "update_ema",
]
