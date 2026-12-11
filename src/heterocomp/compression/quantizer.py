"""Percentile clipping and uniform quantization for b in {2, 4, 8} (Spec v3.0 Section 5.2)."""

from __future__ import annotations

import torch


def uniform_quantize_sparse(
    values: torch.Tensor,
    bit_width: int,
    clip_percentile: float = 99.9,
    precomputed_clip_a: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Symmetric uniform quantization on Top-k values using 99.9th percentile clip bound."""
    if values.numel() == 0:
        return values.clone(), 0.0

    if precomputed_clip_a is not None:
        clip_a = float(precomputed_clip_a.item()) if isinstance(precomputed_clip_a, torch.Tensor) else float(precomputed_clip_a)
    else:
        abs_vals = values.abs()
        clip_a = float(torch.quantile(abs_vals.float(), clip_percentile / 100.0).item())

    if clip_a <= 1e-12:
        return torch.zeros_like(values), 0.0

    levels = (1 << bit_width) - 1
    clipped = torch.clamp(values, -clip_a, clip_a)
    shifted = (clipped + clip_a) / (2.0 * clip_a)
    q_int = torch.round(shifted * levels)
    dequant = (q_int / levels) * (2.0 * clip_a) - clip_a
    return dequant, clip_a
