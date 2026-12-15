"""EMA target tracking and right-censored summary logic (Spec v3.0 Section 7.3 & 8)."""

from __future__ import annotations

from collections.abc import Sequence


def update_ema(prev_ema: float | None, value: float, rho: float = 0.7) -> float:
    """Compute smoothed evaluation score with EMA factor rho=0.7."""
    if prev_ema is None:
        return value
    return rho * prev_ema + (1.0 - rho) * value


def target_streak_stats(ema_scores: Sequence[float], target_score: float) -> dict[str, object]:
    """Describe how often and how long the EMA stayed at or above the target over the full run.

    Reported next to every reached / not-reached label so that a run whose EMA touches the
    target only once (e.g. in the last round) is visible as such instead of a bare "NR".
    """
    rounds_at_or_above = 0
    longest = 0
    current = 0
    first_round: int | None = None
    for idx, score in enumerate(ema_scores):
        if score >= target_score:
            rounds_at_or_above += 1
            current += 1
            longest = max(longest, current)
            if first_round is None:
                first_round = idx + 1
        else:
            current = 0
    return {
        "rounds_at_or_above_target": rounds_at_or_above,
        "longest_streak_at_or_above_target": longest,
        "first_round_at_or_above_target": first_round,
    }


def evaluate_target_censoring(
    ema_scores: Sequence[float],
    cumulative_bytes: Sequence[int],
    target_score: float,
    consecutive_required: int = 2,
) -> dict[str, object]:
    """Detect first target crossing or return explicit right-censored summary."""
    streak_info = target_streak_stats(ema_scores, target_score)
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
                    **streak_info,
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
        **streak_info,
    }
