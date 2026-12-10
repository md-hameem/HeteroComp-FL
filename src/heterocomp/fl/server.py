"""Unbiased active-set server aggregation and `no_update` fallback (Spec v3.0 Section 5.3)."""

from __future__ import annotations

import torch


def aggregate_active_updates(
    global_weights: list[torch.Tensor],
    active_deltas: list[list[torch.Tensor]],
    active_sample_counts: list[int],
    lr_server: float = 1.0,
    norm_clip: float = 10.0,
    eps: float = 1e-8,
) -> list[torch.Tensor]:
    """Aggregate valid client updates by active sample counts; keep w^t if |S_t| == 0."""
    if not active_deltas:
        return [w.clone() for w in global_weights]

    total_samples = float(sum(active_sample_counts)) + eps
    agg = [torch.zeros_like(w) for w in global_weights]
    for delta, n_i in zip(active_deltas, active_sample_counts, strict=True):
        weight = n_i / total_samples
        for idx, d_tensor in enumerate(delta):
            agg[idx] = agg[idx] + weight * d_tensor

    flat_norm = torch.sqrt(sum((g.pow(2).sum() for g in agg), torch.tensor(0.0)))
    clip_scale = min(1.0, norm_clip / (float(flat_norm.item()) + eps))

    return [w - lr_server * clip_scale * g for w, g in zip(global_weights, agg, strict=True)]
