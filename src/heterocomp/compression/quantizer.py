"""Quantizers: mid-tread uniform (4/8-bit), Dual-Init 1-step Lloyd-Max (2-bit), & 1-bit sign."""

from __future__ import annotations

import math

import numpy as np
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


def _lloyd_max_1step_pair(
    abs_vals: np.ndarray,
    c1_init: float,
    c2_init: float,
) -> tuple[float, float, np.ndarray, float]:
    if c1_init > c2_init:
        c1_init, c2_init = c2_init, c1_init
    thresh0 = 0.5 * (c1_init + c2_init)
    m1 = abs_vals <= thresh0
    m2 = ~m1
    c1 = float(abs_vals[m1].mean()) if bool(m1.any()) else c1_init
    c2 = float(abs_vals[m2].mean()) if bool(m2.any()) else c2_init
    if c1 > c2:
        c1, c2 = c2, c1
    thresh1 = 0.5 * (c1 + c2)
    q_mag = np.where(abs_vals <= thresh1, c1, c2).astype(np.float32, copy=False)
    diff = abs_vals - q_mag
    err = float(np.dot(diff, diff))
    return c1, c2, q_mag, err


def dual_init_2bit_quantize_np(
    values: np.ndarray,
    clip_percentile: float = 99.9,
) -> tuple[np.ndarray, float, float]:
    """Symmetric zero-deadzone-free Dual-Init 1-step Lloyd-Max 2-bit quantizer ({-c2,-c1,+c1,+c2})."""
    vals = np.asarray(values, dtype=np.float32)
    if vals.size == 0:
        return vals.copy(), 0.0, 0.0
    abs_vals = np.abs(vals)
    max_a = float(abs_vals.max())
    if max_a <= 1e-12:
        return np.zeros_like(vals, dtype=np.float32), 0.0, 0.0

    if clip_percentile < 100.0 and vals.size > 1:
        nth = max(1, int((1.0 - clip_percentile / 100.0) * vals.size))
        ref_a = float(np.partition(abs_vals, -nth)[-nth])
    else:
        ref_a = max_a
    if ref_a <= 1e-12:
        ref_a = max_a

    # Init A: uniform percentile span; Init B: mean/std heavy-tail split
    mean_a = float(abs_vals.mean())
    std_a = float(abs_vals.std())
    cand_a = _lloyd_max_1step_pair(abs_vals, 0.25 * ref_a, 0.75 * ref_a)
    cand_b = _lloyd_max_1step_pair(
        abs_vals,
        max(1e-12, 0.5 * mean_a),
        min(ref_a, mean_a + 1.5 * std_a),
    )
    c1, c2, q_mag, _ = cand_a if cand_a[3] <= cand_b[3] else cand_b
    q_out = np.where(vals >= 0.0, q_mag, -q_mag).astype(np.float32, copy=False)
    return q_out, float(c1), float(c2)


def scaled_sign_1bit_quantize_np(values: np.ndarray) -> tuple[np.ndarray, float]:
    """L2-optimal 1-bit scaled-sign quantizer (1 bit/coord + 32-bit L1 scale)."""
    vals = np.asarray(values, dtype=np.float32)
    if vals.size == 0:
        return vals.copy(), 0.0
    mu = float(np.mean(np.abs(vals)))
    if mu <= 1e-12:
        return np.zeros_like(vals, dtype=np.float32), 0.0
    q_out = np.where(vals >= 0.0, np.float32(mu), np.float32(-mu)).astype(np.float32, copy=False)
    return q_out, mu
