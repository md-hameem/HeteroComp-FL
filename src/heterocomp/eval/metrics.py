"""EMA target tracking and right-censored summary logic (Spec v3.0 Section 7.3 & 8)."""

from __future__ import annotations

from collections.abc import Sequence


def update_ema(prev_ema: float | None, value: float, rho: float = 0.7) -> float:
    """Compute smoothed evaluation score with EMA factor rho=0.7."""
    if prev_ema is None:
        return value
    return rho * prev_ema + (1.0 - rho) * value


def evaluate_target_censoring(
    ema_scores: Sequence[float],
    cumulative_bytes: Sequence[int],
    target_score: float,
    consecutive_required: int = 2,
) -> dict[str, object]:
    """Detect first target crossing or return explicit right-censored summary."""
    streak = 0
    for idx, score in enumerate(ema_scores):
        if score >= target_score:
            streak += 1
            if streak >= consecutive_required:
                return {
                    "reached_target": True,
                    "round_to_target": idx + 1,
                    "bytes_to_target": cumulative_bytes[idx],
                    "best_score": max(ema_scores),
                }
        else:
            streak = 0

    best = max(ema_scores) if ema_scores else 0.0
    return {
        "reached_target": False,
        "censored_at_round": len(ema_scores),
        "censored_at_bytes": cumulative_bytes[-1] if cumulative_bytes else 0,
        "best_score": best,
        "gap_to_target": target_score - best,
        "report_label": "not reached",
    }
