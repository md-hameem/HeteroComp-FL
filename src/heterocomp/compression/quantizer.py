"""Percentile clipping and zero-centered mid-tread uniform quantization for b in {2, 4, 8}."""

from __future__ import annotations

import math

import torch


def uniform_quantize_sparse(
    values: torch.Tensor,
    bit_width: int,
    clip_percentile: float = 99.9,
    precomputed_clip_a: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Zero-centered symmetric mid-tread quantization with exact 0.0 level and O(d) clipping."""
    if bit_width < 2:
        raise ValueError(f"bit_width must be >= 2, got {bit_width}")
    if values.numel() == 0:
        return values.clone(), 0.0

    if precomputed_clip_a is not None:
        clip_a = (
            float(precomputed_clip_a.item())
            if isinstance(precomputed_clip_a, torch.Tensor)
            else float(precomputed_clip_a)
        )
    else:
        flat_abs = values.abs().reshape(-1).float()
        n = flat_abs.numel()
        if clip_percentile >= 100.0:
            clip_a = float(flat_abs.max().item())
        elif clip_percentile <= 0.0:
            clip_a = float(flat_abs.min().item())
        else:
            k_pos = max(1, min(n, int(math.ceil((clip_percentile / 100.0) * n))))
            clip_a = float(torch.kthvalue(flat_abs, k_pos).values.item())

    if clip_a <= 1e-12:
        return torch.zeros_like(values), 0.0

    # Zero-centered mid-tread symmetric levels: {-half_levels, ..., 0, ..., +half_levels}
    half_levels = float((1 << (bit_width - 1)) - 1)
    step = clip_a / half_levels
    clipped = torch.clamp(values, -clip_a, clip_a)
    q_int = torch.round(clipped / step)
    dequant = q_int * step
    return dequant, clip_a
